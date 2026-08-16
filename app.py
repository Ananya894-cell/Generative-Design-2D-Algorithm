import os
import sys
import tempfile
from pathlib import Path
import torch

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

    best_candidate_index = 0

    for i in range(1, len(results)):

        current_best = results[best_candidate_index][0]
        candidate = results[i][0]

        if deliverable_key(candidate) > deliverable_key(current_best):
            best_candidate_index = i

    overall_best = results[best_candidate_index][0]

    st.info(
        f"🏆 **BEST AMONG ALL CANDIDATES: "
        f"Candidate {best_candidate_index + 1}**\n\n"
        f"Coverage: **{overall_best.layout.coverage_ratio * 100:.1f}%** | "
        f"Score: **{overall_best.score:.4f}** | "
        f"Best Scale: **{overall_best.scale_factor * 100:.0f}%** | "
        f"Cuts: **{overall_best.layout.total_cuts}**"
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

for i, img in enumerate(layout_images):

    st.subheader(f"Layout {i+1}")
    st.image(str(img))

for i, img in enumerate(all_scale_images):

    st.subheader(f"Top 3 Scale Layouts {i+1}")
    st.image(str(img))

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
