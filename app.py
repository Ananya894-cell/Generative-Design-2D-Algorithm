import os
import sys
import tempfile
from pathlib import Path
import torch
import numpy as np

# Disable matplotlib hatching patterns globally to remove striped intersection lines
import matplotlib.patches as patches
_original_patch_init = patches.Patch.__init__
def _new_patch_init(self, *args, **kwargs):
    kwargs['hatch'] = None
    _original_patch_init(self, *args, **kwargs)
patches.Patch.__init__ = _new_patch_init

_original_set_hatch = patches.Patch.set_hatch
def _new_set_hatch(self, hatch):
    return _original_set_hatch(self, None)
patches.Patch.set_hatch = _new_set_hatch

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))
os.chdir(BASE_DIR)

import streamlit as st
from geometry_utils import normalize_polygon
from main import (
    build_inventory, load_inventory_from_folder,
    plot_score_curve, save_per_piece_cuts, visualize, visualize_all,
)
from models import EnvironmentBounds
from phase1_vision import (
    ContourExtractor,
    ImageSilhouetteExtractor,
    SDXLTurboGenerator,
    SilhouetteGenerator
)
from phase2_multiscale import MultiScaleOptimizer
from phase4_fitness import (
    BestLayoutSelector,
    FitnessEvaluator,
    OUTSIDE_TOLERANCE,
    OVERLAP_TOLERANCE,
)
from conversational_ai import chat_with_ai
from cad_export import DXFExporter
from scrap_wms_integration.database_bridge import load_inventory_pieces as load_wms_inventory_pieces


@st.cache_resource(show_spinner="Loading SDXL-Turbo model (first run only)…")
def _load_turbo_pipeline(steps: int):
    gen = SDXLTurboGenerator(output_size=(512, 512), num_inference_steps=steps)
    gen._ensure_pipeline()
    return gen


@st.cache_resource(show_spinner="Loading SDXL (full) model…")
def _load_sdxl_pipeline():
    return SilhouetteGenerator(output_size=(512, 512))


# ---------------------------------------------------------------------------
st.set_page_config(page_title="Generative Design 2D", layout="wide", page_icon="🏠")
st.title("Generative Design 2D")
st.caption("Optimal scrap material placement on a target silhouette.")

BOUNDS        = EnvironmentBounds(width=600, height=500)
FITNESS_W     = (0.10, 0.20, 0.60, 0.10)
LAYOUT_KWARGS = {
    "n_structural_zones": 6,
    "rotation_candidates": [0, 45, 90, 135, 180, 225, 270, 315],
    "min_remaining_area": 2.0,
}

FULL_PUZZLE_COVERAGE = 0.999

# ---------------------------------------------------------------------------
# Additional clean layout visualisation
# ---------------------------------------------------------------------------
def save_clean_scrap_layout(
    result,
    out_path: str,
) -> None:
    """
    Save a clean, opaque view of a layout containing ONLY the final kept
    scrap pieces.

    This is a visualisation-only helper. It does not modify the layout,
    placement, scoring, scale sweep, or any Phase 1-4 computation.

    The target/silhouette polygon is intentionally NOT drawn, so the
    light-blue target area and its boundary cannot appear in this image.
    The exact final `intersection_with_target` geometry is used for each
    scrap piece, which keeps the displayed pieces identical to the pieces
    retained by the existing pipeline.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path as MPath
        from shapely.geometry import Polygon, MultiPolygon, GeometryCollection

        def _add_polygon(ax, polygon, facecolor, edgecolor="k"):
            if polygon is None or polygon.is_empty:
                return

            if isinstance(polygon, Polygon):
                coords = list(polygon.exterior.coords)
                if len(coords) < 3:
                    return

                codes = (
                    [MPath.MOVETO]
                    + [MPath.LINETO] * (len(coords) - 2)
                    + [MPath.CLOSEPOLY]
                )
                ax.add_patch(
                    PathPatch(
                        MPath(coords, codes),
                        facecolor=facecolor,
                        edgecolor=edgecolor,
                        linewidth=0.7,
                        zorder=2,
                    )
                )

                # Preserve holes in the polygon.
                for interior in polygon.interiors:
                    hole_coords = list(interior.coords)
                    if len(hole_coords) < 3:
                        continue
                    hole_codes = (
                        [MPath.MOVETO]
                        + [MPath.LINETO] * (len(hole_coords) - 2)
                        + [MPath.CLOSEPOLY]
                    )
                    ax.add_patch(
                        PathPatch(
                            MPath(hole_coords, hole_codes),
                            facecolor="#f5f5f0",
                            edgecolor=edgecolor,
                            linewidth=0.5,
                            zorder=3,
                        )
                    )
                return

            if isinstance(polygon, (MultiPolygon, GeometryCollection)):
                for geom in polygon.geoms:
                    _add_polygon(ax, geom, facecolor, edgecolor)

        layout = result.layout
        pieces = [
            (pp, pp.intersection_with_target)
            for pp in layout.placed_pieces
            if pp.intersection_with_target is not None
            and not pp.intersection_with_target.is_empty
        ]

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.set_aspect("equal")
        ax.set_facecolor("#f5f5f0")

        colors = cm.Set2(
            np.linspace(0, 1, max(len(pieces), 1))
        )

        for i, (pp, polygon) in enumerate(pieces):
            _add_polygon(
                ax,
                polygon,
                facecolor=(*colors[i][:3], 1.0),
                edgecolor="black",
            )

            # Keep the same piece identification used by the existing
            # visualiser, but do not draw the target/silhouette.
            cx, cy = polygon.centroid.coords[0]
            ax.text(
                cx,
                cy,
                pp.piece.piece_id.replace("_", "\n"),
                ha="center",
                va="center",
                fontsize=6,
                color="#222222",
                zorder=5,
            )

        ax.set_title(
            f"Scale {result.scale_factor:.0%} | "
            f"Score {result.score:.4f} | "
            f"Cuts {layout.total_cuts} | "
            f"Coverage {layout.coverage_ratio * 100:.1f}%",
            fontsize=10,
        )

        ax.autoscale_view()
        ax.margins(0.05)
        ax.set_axis_off()

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    except ImportError:
        # Matplotlib is already required by the existing visualisers.
        # Keep this helper non-fatal just like the existing visualisation code.
        pass
    except Exception as exc:
        print(f"Clean scrap layout visualisation failed: {exc}")



# ---------------------------------------------------------------------------
# Final scale/layout selection
# ---------------------------------------------------------------------------
# A deliverable must be a puzzle partition before it can compete to be the
# "best" result.  These are hard constraints, not trade-offs in the score.
def puzzle_is_valid(result):
    layout = result.layout
    if layout.target_polygon is None or layout.target_polygon.is_empty:
        return False
    return (
        FitnessEvaluator._overlap_area(layout) <= OVERLAP_TOLERANCE
        and FitnessEvaluator._outside_area(layout) <= OUTSIDE_TOLERANCE
    )


def deliverable_key(result):
    """Rank valid near-complete puzzles by cuts, then layout quality."""
    layout = result.layout
    valid = puzzle_is_valid(result)
    return (
        1 if valid else 0,
        1 if valid and layout.coverage_ratio >= FULL_PUZZLE_COVERAGE else 0,
        -int(layout.total_cuts),
        float(result.score) if valid else float("-inf"),
        float(layout.coverage_ratio) if valid else 0.0,
        -float(layout.total_waste_area),
    )

def select_best_deliverable(results):
    if not results:
        return None

    return max(results, key=deliverable_key)

# ---------------------------------------------------------------------------
# Apply pending AI-generated prompt BEFORE sidebar widgets are created
# ---------------------------------------------------------------------------

if "generation_text_prompt" not in st.session_state:
    st.session_state.generation_text_prompt = ""

if "pending_generation_prompt" in st.session_state:
    st.session_state.generation_text_prompt = (
        st.session_state.pending_generation_prompt
    )
    del st.session_state.pending_generation_prompt

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")

    inventory_source = st.radio(
        "Inventory source",
        ["Existing JSON inventory", "ScrapWMS database"],
        index=0,
    )

    mode = st.radio("Input mode",
                    ["Existing image", "SDXL-Turbo", "SDXL (full)"],)

    uploaded_file = None
    steps = 2
    prompt = ""

    if mode == "Existing image":

        uploaded_file = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png", "webp", "avif"]
        )

        prompt = st.text_input(
            "Object prompt (for detection)",
            placeholder="Example: car, bicycle, chair, house..."
        )

    elif mode == "SDXL-Turbo":

        prompt = st.text_input(
            "Text prompt",
            key="generation_text_prompt",
            placeholder="The AI-generated prompt will appear here..."
        )

        steps = st.slider(
            "Inference steps",
            1,
            4,
            2
        )

    elif mode == "SDXL (full)":

        prompt = st.text_input(
            "Text prompt",
            key="generation_text_prompt",
            placeholder="The AI-generated prompt will appear here..."
        )   


    st.divider()
    st.subheader("Scale sweep")
    scale_min = st.slider("Min scale", 0.3, 0.9, 0.4, 0.1)
    scale_max = st.slider("Max scale", 0.5, 1.0, 0.6, 0.1)
    scale_step = st.select_slider(
        "Step", options=[0.05, 0.10, 0.20], value=0.10
    )

    st.divider()
    # Fixed argument error for Streamlit button width compatibility
    run_btn = st.button("Run Pipeline", type="primary")

# ---------------------------------------------------------------------------
# Conversational AI
# ---------------------------------------------------------------------------

st.subheader("AI Design Assistant")

# Store conversation
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# Store final AI-generated SDXL prompt
if "final_design_prompt" not in st.session_state:
    st.session_state.final_design_prompt = None


# Display previous conversation
for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):

        if (
            message["role"] == "assistant"
            and message["content"].startswith("FINAL_PROMPT:")
        ):
            final_text = message["content"].replace(
                "FINAL_PROMPT:", "", 1
            ).strip()

            st.success("Design requirements collected.")
            st.markdown("**Final generation prompt:**")
            st.write(final_text)

        else:
            st.write(message["content"])


# User chat input
user_message = st.chat_input(
    "Describe what you want to design..."
)


if user_message:

    st.session_state.chat_messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )

    with st.chat_message("user"):
        st.write(user_message)

    try:
        ai_reply = chat_with_ai(
            st.session_state.chat_messages
        )

        if ai_reply.startswith("FINAL_PROMPT:"):

            final_prompt = ai_reply.replace(
                "FINAL_PROMPT:", "", 1
            ).strip()

            st.session_state.final_design_prompt = final_prompt
            st.session_state.pending_generation_prompt = final_prompt

            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": ai_reply
                }
            )

            st.rerun()

        else:
            st.session_state.chat_messages.append(
                {
                    "role": "assistant",
                    "content": ai_reply
                }
            )

            with st.chat_message("assistant"):
                st.write(ai_reply)

    except Exception as e:
        st.error(f"Conversational AI error: {e}")

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(mode, prompt, uploaded_file, steps, scale_min, scale_max, scale_step):
    status = st.status("Running pipeline…", expanded=True)
    exported_dxf_paths = []

    # Load ScrapWMS inventory once per pipeline run when that source is selected.
    # The existing JSON/built-in inventory path is unchanged.
    wms_inventory = None
    if inventory_source == "ScrapWMS database":
        status.write("Loading ScrapWMS inventory…")
        wms_inventory = load_wms_inventory_pieces()
        if not wms_inventory:
            st.error("No valid available ScrapWMS scrap polygons were found in the database.")
            return None
        st.info(f"Loaded {len(wms_inventory)} valid ScrapWMS scrap pieces.")

    # ── Phase 1 ──────────────────────────────────────────────────────────
    status.write("Phase 1 — silhouette extraction…")

    if mode == "Existing image":
        if uploaded_file is None:
            st.error("Please upload an image.")
            return None
        suffix = Path(uploaded_file.name).suffix or ".png"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(uploaded_file.read())
            img_path = f.name
        try:
            ext = ImageSilhouetteExtractor(output_size=(512, 512))
            silhouette = ext.extract_from_image(
                image_path=img_path, prompt=prompt,
                output_path=str(BASE_DIR / "silhouette")
            )
        finally:
            os.unlink(img_path)

    elif mode == "SDXL-Turbo":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        gen = _load_turbo_pipeline(steps)

        with torch.inference_mode():
            if torch.cuda.is_available():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    silhouettes = gen.generate(
                        prompt=prompt,
                        output_path=str(BASE_DIR / "silhouette"),
                        raw_output_path=str(BASE_DIR / "generated_raw")
                    )
            else:
                silhouettes = gen.generate(
                    prompt=prompt,
                    output_path=str(BASE_DIR / "silhouette"),
                    raw_output_path=str(BASE_DIR / "generated_raw")
                )

    else:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        gen = _load_sdxl_pipeline()
        
        with torch.inference_mode():
            if torch.cuda.is_available():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    silhouettes = gen.generate(
                        prompt=prompt,
                        output_path=str(BASE_DIR / "silhouette")
                    )
            else:
                silhouettes = gen.generate(
                    prompt=prompt,
                    output_path=str(BASE_DIR / "silhouette")
                )

    if mode == "Existing image":
        silhouettes = [silhouette]

    status.write("Phase 1 — contour extraction...")

    results = []

    for idx, silhouette in enumerate(silhouettes):

        c_ext = ContourExtractor(
            epsilon_factor=0.008,
            min_area_ratio=0.015
        )

        target_poly, raw_contour = c_ext.extract(silhouette)

        if target_poly is None:
            continue

        c_ext.visualize(
            silhouette,
            raw_contour,
            output_path=str(BASE_DIR / f"contour_debug_{idx+1}.png")
        )

        target_norm = normalize_polygon(target_poly, BOUNDS)

        if inventory_source == "ScrapWMS database":
            inventory = list(wms_inventory)
        else:
            inventory = load_inventory_from_folder(bounds=BOUNDS) or build_inventory()

        optimizer = MultiScaleOptimizer(
            inventory=inventory,
            bounds=BOUNDS,
            scale_min=scale_min,
            scale_max=scale_max,
            scale_step=scale_step,
            fitness_weights=FITNESS_W,
            layout_kwargs=LAYOUT_KWARGS
        )

        optimizer.run(target_norm)

        best = select_best_deliverable(optimizer.all_results)

        if best is None:
            continue

        selector = BestLayoutSelector()
        selector.add_all(optimizer.all_results)

        print(
            f"Selected scale={best.scale_factor:.0%} | "
            f"coverage={best.layout.coverage_ratio * 100:.1f}% | "
            f"cuts={best.layout.total_cuts} | "
            f"fitness={best.score:.4f}"
        )

        visualize(
            best,
            out_path=str(BASE_DIR / f"output_layout_{idx+1}.png")
        )

        top_3_results = sorted(
            optimizer.all_results,
            key=deliverable_key,
            reverse=True,
        )[:3]
        top_3_results_by_scale = sorted(
            top_3_results,
            key=lambda r: r.scale_factor,
        )

        visualize_all(
            top_3_results_by_scale,
            best,
            out_path=str(BASE_DIR / f"all_scales_layout_{idx+1}.png")
        )

        # -------------------------------------------------------------
        # Additional clean scrap-only images for every Top-3 scale.
        # This is visualization only; no placement/fitness/pipeline
        # behaviour is changed.
        # -------------------------------------------------------------
        for rank, top_result in enumerate(top_3_results_by_scale, start=1):
            save_clean_scrap_layout(
                top_result,
                out_path=str(
                    BASE_DIR
                    / f"top3_clean_layout_{idx+1}_{rank}.png"
                ),
            )

        # Clean version of the winning layout as well.
        save_clean_scrap_layout(
            best,
            out_path=str(BASE_DIR / f"clean_layout_{idx+1}.png"),
        )

        plot_score_curve(
            selector,
            out_path=str(BASE_DIR / f"score_curve_{idx+1}.png")
        )

        save_per_piece_cuts(
            best,
            out_dir=str(BASE_DIR / f"cuts_output_{idx+1}")
        )

        try:
            exporter = DXFExporter(
                filename=str(BASE_DIR / f"best_layout_{idx+1}.dxf")
            )

            exporter.export(best.layout)

            st.success(
                f"✅ DXF exported successfully: best_layout_{idx+1}.dxf"
            )
            dxf_path = BASE_DIR / f"best_layout_{idx+1}.dxf"

            if dxf_path.exists():
                exported_dxf_paths.append(dxf_path)

        except Exception as e:
            st.error(f"DXF export failed: {e}")
            print("DXF ERROR:", e)

        results.append((best, selector, optimizer.all_results))


    status.update(
        label="Pipeline complete!",
        state="complete"
    )
    st.session_state["exported_dxf_paths"] = exported_dxf_paths

    return results

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if run_btn:

    generation_prompt = prompt

    if mode in ["SDXL-Turbo", "SDXL (full)"]:

        if not generation_prompt.strip():
            st.error(
                "Please complete the AI design conversation "
                "or enter a generation prompt."
            )
            st.stop()

        st.info(
            f"Using generation prompt:\n\n"
            f"{generation_prompt}"
        )

    results = run_pipeline(
        mode,
        generation_prompt,
        uploaded_file,
        steps,
        scale_min,
        scale_max,
        scale_step
    )

    st.session_state["pipeline_results"] = results

# Restore results after Streamlit reruns
results = st.session_state.get("pipeline_results", None)

if results:
    st.subheader("Exported DXF files")

    persisted_dxf_paths = st.session_state.get(
        "exported_dxf_paths", []
    )

    for dxf_path in persisted_dxf_paths:

        if not dxf_path.exists():
            continue

        st.download_button(
            f"Download {dxf_path.name}",
            data=dxf_path.read_bytes(),
            file_name=dxf_path.name,
            mime="application/dxf",
            key=f"persist_{dxf_path.name}",
            on_click="ignore"
        )

    for idx, result in enumerate(results):

        best = result[0]

        coverage = best.layout.coverage_ratio * 100
        score = best.score
        cuts = best.layout.total_cuts
        scale = best.scale_factor * 100

        st.success(
            f"Candidate {idx + 1} | "
            f"Coverage: **{coverage:.1f}%** | "
            f"Score: **{score:.4f}** | "
            f"Best Scale: **{scale:.0f}%** | "
            f"Cuts: **{cuts}**"
        )

else:
    if run_btn:
        st.warning("No valid candidate result was produced.")

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
raw_images = sorted(BASE_DIR.glob("generated_raw_*.png"))
sil_images = sorted(BASE_DIR.glob("silhouette_*.png"))
cont_images = sorted(BASE_DIR.glob("contour_debug_*.png"))
layout_images = sorted(BASE_DIR.glob("output_layout_*.png"))
all_scale_images = sorted(BASE_DIR.glob("all_scales_layout_*.png"))
top3_clean_images = sorted(BASE_DIR.glob("top3_clean_layout_*_*.png"))
clean_layout_images = sorted(BASE_DIR.glob("clean_layout_*.png"))
score_images = sorted(BASE_DIR.glob("score_curve_*.png"))

for i in range(len(sil_images)):

    st.divider()
    st.subheader(f"Candidate {i+1}")

    cols = st.columns(3)

    if i < len(raw_images):
        with cols[0]:
            st.markdown("**Generated image**")
            st.image(str(raw_images[i]))

    with cols[1]:
        st.markdown("**Silhouette**")
        st.image(str(sil_images[i]))

    if i < len(cont_images):
        with cols[2]:
            st.markdown("**Contour**")
            st.image(str(cont_images[i]))

# ---------------------------------------------------------------------------
# Top-3 scale results and side-by-side clean layout display
# ---------------------------------------------------------------------------
for i, img in enumerate(all_scale_images):

    st.divider()
    st.subheader(f"Top 3 Scale Layouts {i+1}")
    st.image(str(img))

    # Get the 3 individual scale clean layout images for this candidate
    candidate_clean = sorted(
        BASE_DIR.glob(f"top3_clean_layout_{i+1}_*.png")
    )

    if candidate_clean:
        st.markdown(f"**Top 3 Scale Layouts {i+1} — Scrap Pieces Only**")
        cols = st.columns(len(candidate_clean))
        for rank, (col, clean_img) in enumerate(zip(cols, candidate_clean), start=1):
            with col:
                st.image(str(clean_img), use_container_width=True)

# ---------------------------------------------------------------------------
# Existing winning-layout outputs and clean winning layouts (with reduced size and ordered sequentially)
# ---------------------------------------------------------------------------
for i in range(max(len(layout_images), len(clean_layout_images))):
    st.divider()
    if i < len(layout_images):
        st.subheader(f"Layout {i+1}")
        st.image(str(layout_images[i]), width=600)
    
    if i < len(clean_layout_images):
        st.subheader(f"Clean Layout {i+1} — Scrap Pieces Only")
        st.image(str(clean_layout_images[i]), width=600)

for i, img in enumerate(score_images):

    st.subheader(f"Score Curve {i+1}")
    st.image(str(img))

# ---------------------------------------------------------------------------
# Per-piece cut diagrams (separate expandable section)
# ---------------------------------------------------------------------------
for i in range(1, len(sil_images) + 1):

    cuts_dir = BASE_DIR / f"cuts_output_{i}"

    if not cuts_dir.exists():
        continue

    cut_pngs = sorted(cuts_dir.glob("*.png"))

    if not cut_pngs:
        continue

    st.divider()
    st.subheader(f"Candidate {i} Cut Diagrams")

    for png in cut_pngs:

        piece_id = png.stem
        json_path = png.with_suffix(".json")

        with st.expander(piece_id):

            st.image(str(png))

            if json_path.exists():

                st.download_button(
                    "Download JSON",
                    data=json_path.read_bytes(),
                    file_name=json_path.name,
                    mime="application/json",
                    key=f"{i}_{piece_id}"
                )