import os
import sys
import tempfile
import hashlib
from io import BytesIO
import importlib.util
import textwrap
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
from sqlite_inventory_loader import load_inventory_from_sqlite
from models import EnvironmentBounds
from phase1_vision import (
    ContourExtractor,
    ImageSilhouetteExtractor,
    SDXLTurboGenerator,
)
from online_image_gen import FluxOnlineGenerator, FluxOnlineError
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
# ---------------------------------------------------------------------------
# ScrapWMS integration
# ---------------------------------------------------------------------------
# Her project remains separate from this project.  The CV pipeline is loaded
# lazily only when the user actually presses "Process Scrap Image".
SCRAP_WMS_ROOT = Path(__file__).resolve().parent / "scrap_wms_integration" / "IISC project"
@st.cache_resource(show_spinner=False)
def _load_scrap_wms_pipeline():
    """Load her pipeline without requiring Pylance/VS Code to resolve it.
    Her pipeline imports marker_detector, scrap_detector, database, and
    semantic_database from her own project directory.  We temporarily add
    her project directory to sys.path while importing the module, then keep
    the loaded module cached.  This has no effect on the normal pipeline path.
    """
    pipeline_path = SCRAP_WMS_ROOT / "pipeline.py"
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"ScrapWMS pipeline.py was not found:\n{pipeline_path}"
        )
    root_str = str(SCRAP_WMS_ROOT)
    added_path = False
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
        added_path = True
    try:
        module_name = "_scrap_wms_pipeline"
        existing = sys.modules.get(module_name)
        if existing is not None:
            return existing
        spec = importlib.util.spec_from_file_location(
            module_name,
            str(pipeline_path),
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not create an import specification for {pipeline_path}"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        if added_path:
            try:
                sys.path.remove(root_str)
            except ValueError:
                pass
def _process_scrapwms_capture(uploaded_image, batch_number: int) -> bool:
    """Run her existing CV pipeline on one uploaded/captured image."""
    if uploaded_image is None:
        st.error("Please upload or capture a ScrapWMS image.")
        return False
    SCRAP_WMS_ROOT.mkdir(parents=True, exist_ok=True)
    capture_dir = SCRAP_WMS_ROOT / "temp_captures"
    capture_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(getattr(uploaded_image, "name", "") or "").suffix or ".png"
    capture_path = capture_dir / f"batch_{batch_number}_capture{suffix}"
    try:
        capture_path.write_bytes(uploaded_image.getvalue())
    except Exception as exc:
        st.error(f"Could not save the ScrapWMS image: {exc}")
        return False
    cv2 = None
    previous_cwd = Path.cwd()
    try:
        # Import OpenCV only for this optional ScrapWMS action.
        import cv2
        pipeline_module = _load_scrap_wms_pipeline()
        image = cv2.imread(str(capture_path))
        if image is None:
            st.error("ScrapWMS could not read the captured/uploaded image.")
            return False
        os.chdir(SCRAP_WMS_ROOT)
        success = bool(
            pipeline_module.process_batch(
                image=image,
                batch_number=int(batch_number),
                capture_path=str(capture_path),
            )
        )
        if success:
            st.success(
                f"ScrapWMS batch {batch_number} processed successfully."
            )
            st.info(
                "The detected scrap pieces were saved to the ScrapWMS database. "
                "Select 'ScrapWMS database' as the inventory source and run the "
                "Generative Design pipeline."
            )
        else:
            st.error(
                f"ScrapWMS batch {batch_number} could not be processed. "
                "Check that the required marker is visible in the image."
            )
        return success
    except Exception as exc:
        st.error(f"ScrapWMS processing error: {exc}")
        return False
    finally:
        os.chdir(previous_cwd)
@st.cache_resource(show_spinner="Loading SDXL-Turbo model (first run only)…")
def _load_turbo_pipeline(steps: int):
    gen = SDXLTurboGenerator(output_size=(512, 512), num_inference_steps=steps)
    gen._ensure_pipeline()
    return gen
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Generative Design 2D", layout="wide", page_icon="🏠")
# ---------------------------------------------------------------------------
# AI Design Assistant UI styling
# Visual-only changes: no pipeline, optimizer, database, or model behaviour
# is changed.
# ---------------------------------------------------------------------------
st.markdown(
    textwrap.dedent("""
<style>
.ai-assistant-shell {
    margin-top: 8px;
    margin-bottom: 16px;
}
.ai-assistant-title {
    font-size: 2rem;
    font-weight: 750;
    letter-spacing: -0.02em;
    margin-bottom: 5px;
}
.ai-assistant-subtitle {
    color: #a9b0bd;
    font-size: 0.95rem;
    margin-bottom: 14px;
}
.design-prompt-card {
    padding: 13px 16px;
    border-radius: 15px;
    border: 1px solid rgba(255,255,255,0.10);
    background: linear-gradient(
        135deg,
        rgba(255,255,255,0.055),
        rgba(255,255,255,0.018)
    );
    margin: 0 0 12px 0;
}
.design-prompt-title {
    font-size: 0.98rem;
    font-weight: 700;
    margin-bottom: 3px;
}
.design-prompt-help {
    color: #a9b0bd;
    font-size: 0.88rem;
}
[data-testid="stChatMessage"] {
    border-radius: 17px;
    padding: 12px 16px;
    margin: 7px 0;
    border: 1px solid rgba(255,255,255,0.065);
    box-shadow: 0 5px 16px rgba(0,0,0,0.10);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(
        135deg,
        rgba(59,130,246,0.12),
        rgba(59,130,246,0.035)
    );
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: linear-gradient(
        135deg,
        rgba(139,92,246,0.105),
        rgba(99,102,241,0.035)
    );
}
.final-prompt-card {
    margin: 10px 0 14px 0;
    padding: 14px 16px;
    border-radius: 15px;
    background: linear-gradient(
        135deg,
        rgba(34,197,94,0.10),
        rgba(16,185,129,0.035)
    );
    border: 1px solid rgba(34,197,94,0.18);
}
.final-prompt-title {
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: 3px;
}
.final-prompt-caption {
    color: #a9b0bd;
    font-size: 0.88rem;
}
[data-testid="stChatInput"] {
    border-radius: 18px;
    border: 1px solid rgba(139,92,246,0.48);
    background: linear-gradient(
        135deg,
        rgba(139,92,246,0.16),
        rgba(59,130,246,0.055)
    );
    box-shadow:
        0 0 0 1px rgba(139,92,246,0.08),
        0 8px 24px rgba(0,0,0,0.16);
    padding: 3px;
}
[data-testid="stChatInput"] textarea {
    font-size: 0.98rem;
    padding-left: 14px;
    padding-right: 12px;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #c5cad4;
    opacity: 1;
}
[data-testid="stChatInput"] textarea {
    font-size: 0.96rem;
    padding-left: 14px;
    padding-right: 12px;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #b7becb;
    opacity: 1;
}
</style>
""").strip(),
    unsafe_allow_html=True,
)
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
# Three-stage winning-layout visualisation
# ---------------------------------------------------------------------------
def save_three_stage_layout(result, out_path: str) -> None:
    """
    Visualisation-only replacement for the winning-layout PNG.
    Panel 1: existing full scrap placement, waste and physical cut lines.
    Panel 2: target silhouette plus the FINAL CUT PIECE OUTLINES only
             (red, no fill), showing how the cut pieces fit together.
    Panel 3: existing clean final kept pieces with their normal colours.
    This function does not change any placement, optimisation, scoring,
    inventory, scale sweep, DXF, or Phase-1/2/3/4 behaviour.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path as MPath
        from shapely.geometry import Polygon, MultiPolygon, GeometryCollection
        layout = result.layout
        colors = cm.Set2(np.linspace(0, 1, max(len(layout.placed_pieces), 1)))
        def add_polygon(ax, polygon, facecolor="none", edgecolor="k",
                        linewidth=0.8, linestyle="-", zorder=2):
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
                        linewidth=linewidth,
                        linestyle=linestyle,
                        zorder=zorder,
                    )
                )
                # Preserve holes.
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
                            facecolor=facecolor,
                            edgecolor=edgecolor,
                            linewidth=linewidth,
                            linestyle=linestyle,
                            zorder=zorder,
                        )
                    )
                return
            if isinstance(polygon, (MultiPolygon, GeometryCollection)):
                for geom in polygon.geoms:
                    add_polygon(
                        ax,
                        geom,
                        facecolor=facecolor,
                        edgecolor=edgecolor,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        zorder=zorder,
                    )
        fig, axes = plt.subplots(1, 3, figsize=(19, 7), constrained_layout=True)
        ax1, ax2, ax3 = axes
        for ax in axes:
            ax.set_aspect("equal")
            ax.set_facecolor("#f5f5f0")
        target = layout.target_polygon
        # ------------------------------------------------------------------
        # PANEL 1 — preserve the existing visual meaning:
        # full landed scrap + waste + red physical cut lines.
        # ------------------------------------------------------------------
        if target is not None and not target.is_empty:
            add_polygon(
                ax1, target,
                facecolor="#ddeeff",
                edgecolor="#2266cc",
                linewidth=2.0,
                zorder=1,
            )
        for i, pp in enumerate(layout.placed_pieces):
            c = colors[i]
            # Draw the source scrap first so its light-red excess remains visible
            # around the final retained piece. The retained piece is drawn on top.
            visual_piece = getattr(pp, "cut_visual_polygon", None)
            if visual_piece is not None and not visual_piece.is_empty:
                add_polygon(
                    ax1,
                    visual_piece,
                    facecolor=(1.0, 0.3, 0.3, 0.25),
                    edgecolor=(0.7, 0.0, 0.0),
                    linewidth=0.5,
                    linestyle="--",
                    zorder=2,
                )
            visual_waste = getattr(pp, "cut_visual_waste", None)
            if visual_waste is not None and not visual_waste.is_empty:
                add_polygon(
                    ax1,
                    visual_waste,
                    facecolor=(1.0, 0.3, 0.3, 0.18),
                    edgecolor=(0.7, 0.0, 0.0),
                    linewidth=0.5,
                    linestyle="--",
                    zorder=2.1,
                )
            if pp.intersection_with_target is not None and not pp.intersection_with_target.is_empty:
                add_polygon(
                    ax1,
                    pp.intersection_with_target,
                    facecolor=(*c[:3], 0.75),
                    edgecolor="k",
                    linewidth=0.6,
                    zorder=3,
                )
            visual_cut_lines = getattr(pp, "cut_visual_lines", []) or []
            for cl in visual_cut_lines:
                xs, ys = cl.geometry.xy
                ax1.plot(
                    xs, ys,
                    color="red",
                    linewidth=1.8,
                    zorder=5,
                    solid_capstyle="round",
                )
            if pp.intersection_with_target is not None and not pp.intersection_with_target.is_empty:
                cx, cy = pp.intersection_with_target.centroid.coords[0]
                ax1.text(
                    cx, cy,
                    pp.piece.piece_id.replace("_", "\n"),
                    ha="center", va="center", fontsize=6,
                    color="#222222", zorder=6,
                )
        if (layout.placement_mode != "fit_boundary"
                and layout.remaining_target is not None
                and not layout.remaining_target.is_empty):
            add_polygon(
                ax1,
                layout.remaining_target,
                facecolor=(1.0, 0.65, 0.0, 0.20),
                edgecolor=(0.8, 0.4, 0.0),
                linewidth=0.8,
                zorder=3,
            )
        ax1.set_title(
            f"1. Scrap Placement + Cut Lines\n"
            f"Scale {result.scale_factor:.0%} | Score {result.score:.4f} | "
            f"Cuts {layout.total_cuts} | Coverage {layout.coverage_ratio * 100:.1f}% | "
            f"Waste {layout.total_waste_area / max(target.area if target else 1.0, 1e-9) * 100:.1f}%",
            fontsize=10,
        )
        # ------------------------------------------------------------------
        # PANEL 2 — this is the requested view:
        # only the FINAL CUT PIECES, in their exact placement, as red outlines
        # with NO colour fill.  The target is only a neutral reference shape.
        # The red outlines are the boundaries of the actual pieces after cut.
        # ------------------------------------------------------------------
        if target is not None and not target.is_empty:
            add_polygon(
                ax2,
                target,
                facecolor="#f5f5f0",
                edgecolor="#222222",
                linewidth=1.8,
                zorder=1,
            )
        for i, pp in enumerate(layout.placed_pieces):
            # Show the mode-specific source scrap as a dashed red outline.
            source_geom = getattr(pp, "cut_visual_polygon", None)
            if source_geom is not None and not source_geom.is_empty:
                add_polygon(
                    ax2,
                    source_geom,
                    facecolor="none",
                    edgecolor="red",
                    linewidth=1.0,
                    linestyle="--",
                    zorder=3,
                )
            # The actual cut piece is the existing committed kept geometry.
            # This is what must match Panel 3 and is never changed by the visual
            # source-selection modes.
            piece_geom = pp.intersection_with_target
            if piece_geom is not None and not piece_geom.is_empty:
                add_polygon(
                    ax2,
                    piece_geom,
                    facecolor="none",
                    edgecolor="red",
                    linewidth=1.4,
                    linestyle="-",
                    zorder=4,
                )
            visual_cut_lines = getattr(pp, "cut_visual_lines", []) or []
            for cl in visual_cut_lines:
                xs, ys = cl.geometry.xy
                ax2.plot(
                    xs, ys,
                    color="red",
                    linewidth=1.2,
                    zorder=5,
                    solid_capstyle="round",
                )
        ax2.set_title(
            "2. Target Silhouette with Scrap Placement Lines\n"
            "Same scrap pieces/positions as Panel 1 | outlines + cut lines only",
            fontsize=10,
        )
        # ------------------------------------------------------------------
        # PANEL 3 — preserve the existing clean final kept-piece view.
        # ------------------------------------------------------------------
        if target is not None and not target.is_empty:
            add_polygon(
                ax3,
                target,
                facecolor="#f5f5f0",
                edgecolor="#222222",
                linewidth=1.2,
                zorder=1,
            )
        for i, pp in enumerate(layout.placed_pieces):
            piece_geom = pp.intersection_with_target
            if piece_geom is None or piece_geom.is_empty:
                continue
            add_polygon(
                ax3,
                piece_geom,
                facecolor=(*colors[i][:3], 1.0),
                edgecolor="black",
                linewidth=0.7,
                zorder=2,
            )
            cx, cy = piece_geom.centroid.coords[0]
            ax3.text(
                cx, cy,
                pp.piece.piece_id.replace("_", "\n"),
                ha="center", va="center", fontsize=6,
                color="#222222", zorder=5,
            )
        ax3.set_title(
            "3. Final Kept Pieces\n"
            "Only the retained pieces inside the target",
            fontsize=10,
        )
        for ax in axes:
            ax.autoscale_view()
            ax.margins(0.05)
        fig.suptitle("Winning Layout — Three-Stage Cutting View", fontsize=13)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"Three-stage layout visualisation failed: {exc}")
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
    """Rank valid layouts by Phase-4 fitness, then coverage and waste."""
    layout = result.layout
    valid = puzzle_is_valid(result)
    return (
        1 if valid else 0,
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
# Optional scrap-shape selection (UI filter only; placement algorithms unchanged)
# ---------------------------------------------------------------------------
def _scrap_preview_png(piece):
    """Render only the scrap outline for the optional selection UI."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from shapely.geometry import Polygon, MultiPolygon, GeometryCollection

        poly = piece.polygon
        fig, ax = plt.subplots(figsize=(1.6, 1.2), dpi=100)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor("white")

        def draw_geom(geom):
            if geom is None or geom.is_empty:
                return
            if isinstance(geom, Polygon):
                x, y = geom.exterior.xy
                ax.fill(x, y, color="#b8d9ef", alpha=1.0)
                ax.plot(x, y, color="#356b8c", linewidth=1.2)
                for ring in geom.interiors:
                    hx, hy = ring.xy
                    ax.fill(hx, hy, color="white")
                    ax.plot(hx, hy, color="#356b8c", linewidth=0.8)
            elif isinstance(geom, (MultiPolygon, GeometryCollection)):
                for child in geom.geoms:
                    draw_geom(child)

        draw_geom(poly)
        ax.margins(0.12)
        buffer = BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0.04,
                    facecolor="white")
        plt.close(fig)
        return buffer.getvalue()
    except Exception:
        return None


def _load_selection_inventory(source):
    """Load the same inventory type used by the pipeline, for shape previews."""
    try:
        if source == "ScrapWMS database":
            return load_wms_inventory_pieces()
        return load_inventory_from_sqlite(
            BASE_DIR / "scrap_inventory.db", bounds=BOUNDS
        ) or build_inventory()
    except Exception as exc:
        st.warning(f"Could not load scrap shapes for selection: {exc}")
        return []


def _scrap_shape_name(piece):
    """Return a human-readable geometric name without exposing inventory IDs."""
    from shapely.geometry import Polygon, MultiPolygon, GeometryCollection
    import math

    geom = piece.polygon
    if geom is None or geom.is_empty:
        return "Irregular"

    # Frames are recognizable by their interior ring.
    polygons = (
        [geom] if isinstance(geom, Polygon)
        else [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    )
    if not polygons:
        return "Irregular"
    poly = max(polygons, key=lambda g: g.area)
    if len(poly.interiors) > 0:
        return "Frame"

    # Ignore the repeated closing coordinate when counting vertices.
    coords = list(poly.exterior.coords)[:-1]
    count = len(coords)
    if count < 3:
        return "Irregular"

    # Circle-like scraps are usually stored as many short polygon edges.
    circularity = (4.0 * math.pi * poly.area / (poly.length ** 2)) if poly.length else 0.0
    if count >= 8 and circularity >= 0.78:
        return "Circle"

    # Compare the shape to its minimum rotated bounding rectangle.
    try:
        min_rect = poly.minimum_rotated_rectangle
        rect_coords = list(min_rect.exterior.coords)[:-1]
        if len(rect_coords) == 4:
            sides = [
                math.hypot(
                    rect_coords[(i + 1) % 4][0] - rect_coords[i][0],
                    rect_coords[(i + 1) % 4][1] - rect_coords[i][1],
                )
                for i in range(4)
            ]
            short_side = max(min(sides[0], sides[1]), 1e-9)
            long_side = max(sides[0], sides[1])
            rect_area = max(min_rect.area, 1e-9)
            rectangularity = poly.area / rect_area
            if rectangularity >= 0.94:
                if abs(long_side - short_side) / long_side <= 0.08:
                    return "Square"
                return "Rectangle"
    except Exception:
        pass

    # Triangle, pentagon, hexagon, etc. where the vertex count is meaningful.
    if count == 3:
        return "Triangle"
    if count == 5:
        return "Pentagon"
    if count == 6:
        return "Hexagon"
    if count == 8:
        return "Octagon"
    return "Irregular"


def _render_scrap_selection(source):
    """Show scrap previews with checkboxes; no selection means all scraps."""
    preview_inventory = _load_selection_inventory(source)
    selected_ids = []
    if not preview_inventory:
        st.caption("No scrap shapes are available to preview.")
        return selected_ids

    st.markdown("**Optional scrap selection**")
    st.caption(
        "Select one or more shapes to use only those scraps. "
        "Leave all unchecked to use the full inventory."
    )
    # Each scrap row contains only the shape preview and its checkbox.
    for index, piece in enumerate(preview_inventory):
        key_hash = hashlib.sha1(str(piece.piece_id).encode("utf-8")).hexdigest()[:12]
        checkbox_key = f"scrap_shape_selected_{source}_{key_hash}"
        preview_col, check_col = st.columns(
            [1.0, 0.8], vertical_alignment="center"
        )
        preview = _scrap_preview_png(piece)
        with preview_col:
            if preview:
                # Keep the sidebar thumbnails compact, as in the original UI.
                st.image(preview, width=65)
        with check_col:
            if st.checkbox("", key=checkbox_key, help="Select this scrap piece"):
                selected_ids.append(piece.piece_id)
    return selected_ids


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuration")
    inventory_source = st.radio(
        "Inventory source",
        ["SQLite inventory", "ScrapWMS database"],
        index=0,
    )
    selected_scrap_ids = _render_scrap_selection(inventory_source)
    # Empty selection deliberately means no filtering (existing workflow).
    st.session_state["selected_scrap_ids"] = selected_scrap_ids
    scrapwms_image = None
    scrapwms_batch_number = None
    process_scrapwms_btn = False
    if inventory_source == "ScrapWMS database":
        st.divider()
        st.subheader("ScrapWMS")
        scrapwms_input_mode = st.radio(
            "Scrap image input",
            ["Upload image", "Camera"],
            index=0,
            key="scrapwms_input_mode",
        )
        if scrapwms_input_mode == "Upload image":
            scrapwms_image = st.file_uploader(
                "Upload scrap image",
                type=["jpg", "jpeg", "png", "webp"],
                key="scrapwms_upload",
            )
        else:
            scrapwms_image = st.camera_input(
                "Capture scrap image",
                key="scrapwms_camera",
            )
        scrapwms_batch_number = st.number_input(
            "Batch number",
            min_value=1,
            step=1,
            value=1,
            key="scrapwms_batch_number",
        )
        process_scrapwms_btn = st.button(
            "Process Scrap Image",
            type="secondary",
            key="process_scrapwms",
        )
    # -------------------------------------------------------------------
    # Conversational AI generation mode
    # The end user explicitly chooses the backend.
    # There is no automatic switching between Online and Offline modes.
    # -------------------------------------------------------------------
    ai_conversation_choice = st.radio(
        "AI conversation modes",
        [
            "Online Conversation",
            "Offline Conversation",
        ],
        index=0,
        key="ai_conversation_choice",
    )
    ai_conversation_backend = (
        "online"
        if ai_conversation_choice == "Online Conversation"
        else "offline"
    )
    # -------------------------------------------------------------------
    # Scrap placement mode
    # This selection is passed to Phase 3 only.  All existing pipeline,
    # optimization, scale, speed, and output settings remain unchanged.
    # -------------------------------------------------------------------
    placement_mode_label = st.radio(
        "Scrap placement modes",
        [
            "Cut to geometry — large pieces",
            "Cut to geometry — near fitting",
            "Completely fit to boundary",
        ],
        index=0,
        key="placement_mode_label",
    )
    placement_mode = {
        "Cut to geometry — large pieces": "cut_large",
        "Cut to geometry — near fitting": "cut_near_fit",
        "Completely fit to boundary": "fit_boundary",
    }[placement_mode_label]
    mode = st.radio("Input modes",
                    ["Existing image", "SDXL-Turbo"],)
    uploaded_file = None
    steps = 2
    prompt = ""
    image_backend = "offline"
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
        # Image generation backend.  Offline = the local SDXL-Turbo model
        # (unchanged).  Online = FLUX on Cloudflare Workers AI.
        image_backend_label = st.radio(
            "Image generation",
            ["Online Generation", "Offline Generation"],
            index=1,
            key="image_generation_backend",
        )
        image_backend = (
            "online" if image_backend_label.startswith("Online") else "offline"
        )
        prompt = st.text_input(
            "Text prompt",
            key="generation_text_prompt",
            placeholder="The AI-generated prompt will appear here..."
        )
        if image_backend == "offline":
            steps = st.slider(
                "Inference steps",
                1,
                4,
                2
            )
        else:
            st.caption(
                "Runs FLUX on Cloudflare. No GPU or model download needed; "
                "internet required."
            )
    st.divider()
    st.subheader("Scale sweep")
    scale_min = st.slider("Min scale", 0.3, 0.9, 0.4, 0.1)
    # Keep the Max scale slider visible in every mode. Reset its default only
    # when the placement mode changes: Complete Fit starts at 100%, while the
    # other modes retain their original 60% default.
    if st.session_state.get("_scale_slider_placement_mode") != placement_mode:
        st.session_state["max_scale_slider"] = (
            1.0 if placement_mode == "fit_boundary" else 0.6
        )
        st.session_state["_scale_slider_placement_mode"] = placement_mode
    scale_max = st.slider(
        "Max scale", 0.5, 1.0, step=0.1, key="max_scale_slider"
    )
    scale_step = st.select_slider(
        "Step", options=[0.05, 0.10, 0.20], value=0.10
    )
    st.divider()
    # Fixed argument error for Streamlit button width compatibility
    run_btn = st.button("Run Pipeline", type="primary")
# Process ScrapWMS CV input as a separate optional action.
# It does not alter the normal Generative Design run path.
if process_scrapwms_btn:
    _process_scrapwms_capture(
        scrapwms_image,
        int(scrapwms_batch_number),
    )
# ---------------------------------------------------------------------------
# Conversational AI
# ---------------------------------------------------------------------------
st.markdown(
    textwrap.dedent("""
<div class="ai-assistant-shell">
<div class="ai-assistant-title">AI Design Assistant</div>
<div class="ai-assistant-subtitle">Describe the object you want to create and refine it step by step.</div>
<div class="design-prompt-card">
<div class="design-prompt-title">✨ Describe your object</div>
<div class="design-prompt-help">Start with the object name, then add any shape, style, or design details you want below.</div>
</div>
</div>
""").strip(),
    unsafe_allow_html=True,
)
# Store conversation
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
# Store final AI-generated SDXL prompt
if "final_design_prompt" not in st.session_state:
    st.session_state.final_design_prompt = None
# Display previous conversation
for message in st.session_state.chat_messages:
    avatar = "👤" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        if (
            message["role"] == "assistant"
            and message["content"].startswith("FINAL_PROMPT:")
        ):
            final_text = message["content"].replace(
                "FINAL_PROMPT:", "", 1
            ).strip()
            st.markdown(
                textwrap.dedent("""
<div class="final-prompt-card">
<div class="final-prompt-title">✨ Design requirements collected</div>
<div class="final-prompt-caption">Final generation prompt</div>
</div>
""").strip(),
                unsafe_allow_html=True,
            )
            st.code(final_text, language="text")
        else:
            st.write(message["content"])
# User chat input
user_message = st.chat_input(
    "✨ Describe your object or design…"
)
if user_message:
    st.session_state.chat_messages.append(
        {
            "role": "user",
            "content": user_message
        }
    )
    with st.chat_message("user", avatar="👤"):
        st.write(user_message)
    try:
        ai_reply = chat_with_ai(
            st.session_state.chat_messages,
            backend=ai_conversation_backend,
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
            with st.chat_message("assistant", avatar="🤖"):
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
    elif mode == "SDXL-Turbo" and image_backend == "online":
        # Online generation: FLUX on Cloudflare.  Produces the same files
        # (generated_raw_N.png, silhouette_N.png) and the same kind of
        # silhouette masks as the offline path below.
        status.write("Phase 1 — generating images online (FLUX)…")
        try:
            silhouettes = FluxOnlineGenerator(output_size=(512, 512)).generate(
                prompt=prompt,
                output_path=str(BASE_DIR / "silhouette"),
                raw_output_path=str(BASE_DIR / "generated_raw")
            )
        except FluxOnlineError as exc:
            status.update(label="Online image generation failed", state="error")
            st.error(
                f"Online generation failed: {exc}\n\n"
                "Check your internet connection and .env keys, "
                "or switch to Offline (SDXL-Turbo)."
            )
            return None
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
            inventory = load_inventory_from_sqlite(
                BASE_DIR / "scrap_inventory.db",
                bounds=BOUNDS,
            ) or build_inventory()

        # Apply the optional UI selection before Phase 2/3.  With no selected
        # shapes, preserve the original full-inventory workflow exactly.
        selected_ids = set(st.session_state.get("selected_scrap_ids", []))
        if selected_ids:
            inventory = [
                piece for piece in inventory if piece.piece_id in selected_ids
            ]
            if not inventory:
                st.error(
                    "The selected scrap shapes are not available in the current "
                    "inventory. Please select the shapes again."
                )
                return None

        optimizer = MultiScaleOptimizer(
            inventory=inventory,
            bounds=BOUNDS,
            scale_min=scale_min,
            scale_max=scale_max,
            scale_step=scale_step,
            fitness_weights=FITNESS_W,
            layout_kwargs={
                **LAYOUT_KWARGS,
                "placement_mode": placement_mode,
            }
        )
        optimizer.run(target_norm)
        selector = BestLayoutSelector()
        selector.add_all(optimizer.all_results)
        best = selector.best()
        if best is None:
            continue
        print(
            f"Selected scale={best.scale_factor:.0%} | "
            f"coverage={best.layout.coverage_ratio * 100:.1f}% | "
            f"cuts={best.layout.total_cuts} | "
            f"fitness={best.score:.4f}"
        )
        save_three_stage_layout(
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
    if mode == "SDXL-Turbo":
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
        candidate_dxf = BASE_DIR / f"best_layout_{idx + 1}.dxf"
        if candidate_dxf.exists():
            st.download_button(
                f"Download Candidate {idx + 1} DXF",
                data=candidate_dxf.read_bytes(),
                file_name=candidate_dxf.name,
                mime="application/dxf",
                key=f"candidate_dxf_{idx + 1}",
                on_click="ignore",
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
    st.image(str(img), width=1120)
    # Get the 3 individual scale clean layout images for this candidate
    candidate_clean = sorted(
        BASE_DIR.glob(f"top3_clean_layout_{i+1}_*.png")
    )
    if candidate_clean:
        st.markdown(f"**Top 3 Scale Layouts {i+1} — Scrap Pieces Only**")
        cols = st.columns(len(candidate_clean))
        for rank, (col, clean_img) in enumerate(zip(cols, candidate_clean), start=1):
            with col:
                st.image(str(clean_img), width="stretch")
# ---------------------------------------------------------------------------
# Existing winning-layout outputs and clean winning layouts (with reduced size and ordered sequentially)
# ---------------------------------------------------------------------------
for i in range(max(len(layout_images), len(clean_layout_images))):
    st.divider()
    if i < len(layout_images):
        st.subheader(f"Layout {i+1}")
        st.image(str(layout_images[i]), width=1100)
    if i < len(clean_layout_images):
        st.subheader(f"Clean Layout {i+1} — Scrap Pieces Only")
        st.image(str(clean_layout_images[i]), width=320)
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