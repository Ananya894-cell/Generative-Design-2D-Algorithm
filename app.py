import os
import sys
import tempfile
import shutil
import hashlib
from io import BytesIO
import importlib.util
import textwrap
from pathlib import Path
import sqlite3
import json
import re
import uuid
from datetime import datetime, timezone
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
# Persistent generation-results database (separate from scrap_inventory.db)
# ---------------------------------------------------------------------------
RESULTS_DB = BASE_DIR / "generative_design_results_new.db"


def _target_name_from_prompt(prompt):
    """Return a short object name for UI/database labels, never the full prompt."""
    value = " ".join(str(prompt or "").strip().split()).lower()
    known = [
        (r"\bbison\b", "Bison"),
        (r"\b(wolf|wolves)\b", "Wolf"),
        (r"\b(cottage|house|home|bungalow|cabin)\b", "House"),
        (r"\bbuffalo(?:es)?\b", "Buffalo"),
        (r"\b(highland cow|holstein cow|cow|cattle)\b", "Cow"),
        (r"\brabbit\b", "Rabbit"),
        (r"\bbutterfly\b", "Butterfly"),
        (r"\bhorse\b", "Horse"),
        (r"\bsheep\b", "Sheep"),
        (r"\b(mountain goat|goat)\b", "Goat"),
        (r"\bfox\b", "Fox"),
        (r"\bdeer\b", "Deer"),
        (r"\belephant\b", "Elephant"),
        (r"\b(cat|kitten)\b", "Cat"),
        (r"\b(dog|puppy)\b", "Dog"),
        (r"\btree\b", "Tree"),
        (r"\b(car|vehicle)\b", "Car"),
        (r"\b(bird|eagle|owl|parrot)\b", "Bird"),
        (r"\bfish\b", "Fish"),
        (r"\bchair\b", "Chair"),
        (r"\btable\b", "Table"),
    ]
    for pattern, label in known:
        if re.search(pattern, value):
            return label
    # Fallback: use a short first phrase rather than exposing the full prompt.
    value = re.sub(r"^(a|an|the)\s+", "", value)
    value = re.sub(r"^(photorealistic|realistic|3d|3-d)\s+", "", value)
    first = re.split(r"[,.;:]", value, maxsplit=1)[0].strip()
    words = first.split()
    return " ".join(words[:3]).title() if words else "Target"

def _results_connection():
    conn = sqlite3.connect(str(RESULTS_DB), timeout=30)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn

def _save_preferred_candidate(run_id, candidate_index):
    """Save the user's preferred candidate for one generation run."""
    if not run_id or candidate_index is None:
        return
    preference_key = f"preferred_candidate:{run_id}"
    with _results_connection() as conn:
        conn.execute(
            """INSERT INTO gd_generation_preferences
               (preference_key, run_id, candidate_index, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(preference_key) DO UPDATE SET
                   run_id=excluded.run_id,
                   candidate_index=excluded.candidate_index,
                   updated_at=excluded.updated_at""",
            (preference_key, str(run_id), int(candidate_index), _utc_now()),
        )


def _get_preferred_candidate(run_id):
    """Return the user's selected candidate index for a run, if one exists."""
    if not run_id:
        return None
    try:
        with _results_connection() as conn:
            row = conn.execute(
                """SELECT candidate_index FROM gd_generation_preferences
                   WHERE preference_key=? AND run_id=?""",
                (f"preferred_candidate:{run_id}", str(run_id)),
            ).fetchone()
        return int(row[0]) if row else None
    except sqlite3.Error as exc:
        print(f"Could not read preferred candidate: {exc}")
        return None


def _init_results_db():
    """Create result tables if needed; never drop or overwrite historical rows."""
    with _results_connection() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS gd_generation_runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            finished_at TEXT,
            placement_mode TEXT NOT NULL,
            placement_mode_label TEXT NOT NULL,
            target_name TEXT,
            prompt TEXT,
            input_mode TEXT,
            image_backend TEXT,
            inventory_source TEXT,
            scale_min REAL,
            scale_max REAL,
            scale_step REAL,
            status TEXT NOT NULL DEFAULT 'running',
            error TEXT
        );
        CREATE TABLE IF NOT EXISTS gd_generation_targets (
            target_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            candidate_index INTEGER NOT NULL,
            target_wkt TEXT,
            score REAL,
            scale_factor REAL,
            coverage REAL,
            cuts INTEGER,
            waste_area REAL,
            target_area REAL,
            valid_layout INTEGER NOT NULL DEFAULT 0,
            perfect_complete_fit INTEGER NOT NULL DEFAULT 0,
            metrics_json TEXT,
            UNIQUE(run_id, candidate_index)
        );
        CREATE TABLE IF NOT EXISTS gd_generation_artifacts (
            artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            candidate_index INTEGER NOT NULL DEFAULT 0,
            artifact_type TEXT NOT NULL,
            file_name TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            content BLOB NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS gd_generation_placements (
            placement_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            candidate_index INTEGER NOT NULL,
            piece_id TEXT,
            source_id TEXT,
            geometry_wkt TEXT,
            area REAL,
            placement_json TEXT
        );
        CREATE TABLE IF NOT EXISTS gd_generation_preferences (
            preference_key TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            candidate_index INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_runs_mode_created
            ON gd_generation_runs(placement_mode, created_at);
        CREATE INDEX IF NOT EXISTS idx_targets_run
            ON gd_generation_targets(run_id, candidate_index);
        CREATE INDEX IF NOT EXISTS idx_artifacts_run
            ON gd_generation_artifacts(run_id, candidate_index, artifact_type);

        -- Structured parametric snapshots for downstream PostgreSQL/CDE/RAG/MCP work.
        CREATE TABLE IF NOT EXISTS gd_generation_parameters (
            parameter_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            candidate_index INTEGER,
            phase TEXT NOT NULL,
            parameter_name TEXT NOT NULL,
            value_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_parameters_run
            ON gd_generation_parameters(run_id, candidate_index, phase);

        CREATE TABLE IF NOT EXISTS gd_inventory_snapshots (
            inventory_snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            candidate_index INTEGER NOT NULL,
            piece_id TEXT NOT NULL,
            inventory_source TEXT,
            source_id TEXT,
            batch_id TEXT,
            area REAL,
            perimeter REAL,
            bounds_json TEXT,
            polygon_wkt TEXT,
            properties_json TEXT,
            UNIQUE(run_id, candidate_index, piece_id)
        );
        CREATE INDEX IF NOT EXISTS idx_inventory_run
            ON gd_inventory_snapshots(run_id, candidate_index);

        CREATE TABLE IF NOT EXISTS gd_generation_scale_results (
            scale_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            target_id INTEGER NOT NULL REFERENCES gd_generation_targets(target_id),
            candidate_index INTEGER NOT NULL,
            scale_index INTEGER NOT NULL,
            scale_factor REAL,
            score REAL,
            coverage REAL,
            cuts INTEGER,
            waste_area REAL,
            target_area REAL,
            valid_layout INTEGER NOT NULL DEFAULT 0,
            metrics_json TEXT,
            UNIQUE(run_id, candidate_index, scale_index)
        );
        CREATE INDEX IF NOT EXISTS idx_scale_target
            ON gd_generation_scale_results(target_id, scale_index);

        CREATE TABLE IF NOT EXISTS gd_generation_placement_details (
            placement_detail_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES gd_generation_runs(run_id),
            target_id INTEGER NOT NULL REFERENCES gd_generation_targets(target_id),
            scale_result_id INTEGER REFERENCES gd_generation_scale_results(scale_result_id),
            candidate_index INTEGER NOT NULL,
            placement_index INTEGER NOT NULL,
            piece_id TEXT,
            source_id TEXT,
            batch_id TEXT,
            source_geometry_wkt TEXT,
            placed_geometry_wkt TEXT,
            kept_geometry_wkt TEXT,
            kept_area REAL,
            placement_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_placement_details_target
            ON gd_generation_placement_details(target_id, scale_result_id);

        CREATE VIEW IF NOT EXISTS gd_large_fit_runs AS
            SELECT * FROM gd_generation_runs WHERE placement_mode = 'cut_large';
        CREATE VIEW IF NOT EXISTS gd_near_fit_runs AS
            SELECT * FROM gd_generation_runs WHERE placement_mode = 'cut_near_fit';
        CREATE VIEW IF NOT EXISTS gd_complete_fit_runs AS
            SELECT * FROM gd_generation_runs WHERE placement_mode = 'fit_boundary';
        CREATE VIEW IF NOT EXISTS gd_complete_fit_target_comparison AS
            SELECT r.run_id, r.created_at, r.prompt, r.placement_mode,
                   t.candidate_index, t.score, t.scale_factor, t.coverage,
                   t.cuts, t.waste_area, t.target_area, t.valid_layout,
                   t.perfect_complete_fit, t.metrics_json
            FROM gd_generation_runs AS r
            JOIN gd_generation_targets AS t ON t.run_id = r.run_id
            WHERE r.placement_mode = 'fit_boundary';
        """)
        # Additive migration: existing databases and historical artifacts remain intact.
        artifact_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(gd_generation_artifacts)")
        }
        if "target_id" not in artifact_columns:
            conn.execute(
                "ALTER TABLE gd_generation_artifacts ADD COLUMN target_id INTEGER "
                "REFERENCES gd_generation_targets(target_id)"
            )
        run_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(gd_generation_runs)")
        }
        if "target_name" not in run_columns:
            conn.execute("ALTER TABLE gd_generation_runs ADD COLUMN target_name TEXT")
        # Backfill relational artifact links for records written by older versions.
        conn.execute("""
            UPDATE gd_generation_artifacts
               SET target_id = (
                   SELECT t.target_id
                     FROM gd_generation_targets AS t
                    WHERE t.run_id = gd_generation_artifacts.run_id
                      AND t.candidate_index = gd_generation_artifacts.candidate_index
                    LIMIT 1
               )
             WHERE target_id IS NULL
               AND candidate_index > 0
               AND EXISTS (
                   SELECT 1 FROM gd_generation_targets AS t
                    WHERE t.run_id = gd_generation_artifacts.run_id
                      AND t.candidate_index = gd_generation_artifacts.candidate_index
               )
        """)
        # Keep a short target label separate from the detailed generation prompt.
        for old_run_id, old_prompt in conn.execute(
            "SELECT run_id, prompt FROM gd_generation_runs WHERE target_name IS NULL"
        ).fetchall():
            conn.execute(
                "UPDATE gd_generation_runs SET target_name=? WHERE run_id=?",
                (_target_name_from_prompt(old_prompt), old_run_id),
            )
        # Refresh short labels that were stored from the generic fallback
        # (for example "American Bison Standing" / "Grey Wolf Standing") so
        # the object names shown in the UI are clean ("Bison", "Wolf").
        for old_run_id, old_prompt, old_name in conn.execute(
            "SELECT run_id, prompt, target_name FROM gd_generation_runs"
        ).fetchall():
            new_name = _target_name_from_prompt(old_prompt)
            if new_name != old_name:
                conn.execute(
                    "UPDATE gd_generation_runs SET target_name=? WHERE run_id=?",
                    (new_name, old_run_id),
                )

        # Backfill a truthful best-candidate snapshot for older targets that predate
        # the scale/placement detail tables. scale_index=0 means historical best only;
        # it must not be mistaken for a full Phase-2 scale sweep.
        legacy_targets = conn.execute("""
            SELECT t.target_id, t.run_id, t.candidate_index, t.scale_factor,
                   t.score, t.coverage, t.cuts, t.waste_area, t.target_area,
                   t.valid_layout, t.metrics_json
              FROM gd_generation_targets AS t
             WHERE NOT EXISTS (
                 SELECT 1 FROM gd_generation_scale_results AS s
                  WHERE s.target_id=t.target_id
             )
        """).fetchall()
        for target_row in legacy_targets:
            (target_id, old_run_id, candidate_index, scale_factor, score,
             coverage, cuts, waste_area, target_area, valid_layout, metrics_json) = target_row
            cur = conn.execute("""
                INSERT INTO gd_generation_scale_results
                (run_id, target_id, candidate_index, scale_index, scale_factor,
                 score, coverage, cuts, waste_area, target_area, valid_layout, metrics_json)
                VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (old_run_id, target_id, candidate_index, scale_factor, score,
                  coverage, cuts, waste_area, target_area, valid_layout, metrics_json))
            historical_scale_id = cur.lastrowid
            old_placements = conn.execute("""
                SELECT piece_id, source_id, geometry_wkt, area, placement_json
                  FROM gd_generation_placements
                 WHERE run_id=? AND candidate_index=?
                 ORDER BY placement_id
            """, (old_run_id, candidate_index)).fetchall()
            for placement_index, placement in enumerate(old_placements):
                piece_id, source_id, geometry_wkt, area, placement_json = placement
                conn.execute("""
                    INSERT INTO gd_generation_placement_details
                    (run_id, target_id, scale_result_id, candidate_index,
                     placement_index, piece_id, source_id, kept_geometry_wkt,
                     kept_area, placement_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (old_run_id, target_id, historical_scale_id, candidate_index,
                      placement_index, piece_id, source_id, geometry_wkt, area,
                      placement_json))
_init_results_db()

def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _jsonable(value, depth=0):
    """Convert runtime values into bounded JSON-safe snapshots for the results DB."""
    if depth > 5:
        return repr(value)[:500]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": "bytes", "length": len(value)}
    # Shapely geometries: retain exact geometry plus useful parametric values.
    if hasattr(value, "wkt") and hasattr(value, "area") and hasattr(value, "bounds"):
        try:
            return {
                "geometry_type": getattr(value, "geom_type", type(value).__name__),
                "wkt": value.wkt,
                "area": float(value.area),
                "length": float(value.length),
                "bounds": [float(v) for v in value.bounds],
                "is_empty": bool(value.is_empty),
                "is_valid": bool(value.is_valid),
            }
        except Exception:
            return repr(value)[:500]
    if isinstance(value, dict):
        return {
            str(k): _jsonable(v, depth + 1)
            for k, v in list(value.items())[:250]
            if not str(k).startswith("_")
        }
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v, depth + 1) for v in list(value)[:500]]
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist(), depth + 1)
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return {
                str(k): _jsonable(v, depth + 1)
                for k, v in list(vars(value).items())[:250]
                if not str(k).startswith("_")
            }
        except Exception:
            pass
    return repr(value)[:500]


def _safe_json(value):
    try:
        return json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False)
    except Exception:
        try:
            return json.dumps(str(value), ensure_ascii=False)
        except Exception:
            return "{}"


def _save_parameter_snapshot(run_id, candidate_index, phase, parameters):
    """Persist run/candidate configuration and computed parameters as key/value rows."""
    if not parameters:
        return
    rows = []
    for key, value in parameters.items():
        rows.append((
            str(run_id), candidate_index, str(phase), str(key),
            _safe_json(value), _utc_now()
        ))
    with _results_connection() as conn:
        conn.executemany(
            """INSERT INTO gd_generation_parameters
               (run_id, candidate_index, phase, parameter_name, value_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            rows,
        )


def _save_inventory_snapshot(run_id, candidate_index, inventory, inventory_source):
    """Save the exact scrap inventory available to a target candidate."""
    if not inventory:
        return
    rows = []
    for piece in inventory:
        geom = getattr(piece, "polygon", None)
        try:
            polygon_wkt = geom.wkt if geom is not None and not geom.is_empty else None
            area = float(geom.area) if geom is not None and not geom.is_empty else None
            perimeter = float(geom.length) if geom is not None and not geom.is_empty else None
            bounds = [float(v) for v in geom.bounds] if geom is not None and not geom.is_empty else None
        except Exception:
            polygon_wkt, area, perimeter, bounds = None, None, None, None
        piece_id = str(getattr(piece, "piece_id", "")) or "unknown"
        source_id = None
        batch_id = None
        for attr in ("source_scrap_id", "scrap_id", "source_id"):
            value = getattr(piece, attr, None)
            if value is not None:
                source_id = str(value)
                break
        for attr in ("batch_id", "source_batch_id", "batch_number"):
            value = getattr(piece, attr, None)
            if value is not None:
                batch_id = str(value)
                break
        rows.append((
            run_id, int(candidate_index), piece_id, str(inventory_source or ""),
            source_id, batch_id, area, perimeter,
            _safe_json(bounds), polygon_wkt, _safe_json(vars(piece) if hasattr(piece, "__dict__") else {})
        ))
    with _results_connection() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO gd_inventory_snapshots
               (run_id, candidate_index, piece_id, inventory_source, source_id,
                batch_id, area, perimeter, bounds_json, polygon_wkt, properties_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )


def _save_layout_details(run_id, target_id, candidate_index, scale_index, result):
    """Persist each scale's metrics and each placed scrap's full parametric snapshot."""
    layout = result.layout
    valid = bool(puzzle_is_valid(result))
    target_area = float(layout.target_polygon.area) if layout.target_polygon is not None else 0.0
    scale_metrics = {
        "score": float(result.score),
        "scale_factor": float(result.scale_factor),
        "coverage": float(getattr(layout, "coverage_ratio", 0.0) or 0.0),
        "cuts": int(getattr(layout, "total_cuts", 0) or 0),
        "waste_area": float(getattr(layout, "total_waste_area", 0.0) or 0.0),
        "target_area": target_area,
        "valid_layout": valid,
        "placement_mode": getattr(layout, "placement_mode", None),
        "layout": vars(layout) if hasattr(layout, "__dict__") else {},
    }
    with _results_connection() as conn:
        cur = conn.execute(
            """INSERT OR REPLACE INTO gd_generation_scale_results
               (run_id, target_id, candidate_index, scale_index, scale_factor,
                score, coverage, cuts, waste_area, target_area, valid_layout,
                metrics_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, int(target_id), int(candidate_index), int(scale_index),
             float(result.scale_factor), float(result.score),
             scale_metrics["coverage"], scale_metrics["cuts"],
             scale_metrics["waste_area"], target_area, int(valid),
             _safe_json(scale_metrics)),
        )
        scale_result_id = cur.lastrowid

        for placement_index, pp in enumerate(getattr(layout, "placed_pieces", []) or []):
            piece = getattr(pp, "piece", None)
            kept = getattr(pp, "intersection_with_target", None)
            def _geom_wkt(obj):
                try:
                    return obj.wkt if obj is not None and not obj.is_empty else None
                except Exception:
                    return None
            piece_geom = getattr(piece, "polygon", None) if piece is not None else None
            # The placed (rotated/translated) geometry may be stored under a
            # different attribute name depending on the model version.
            placed_geom = None
            for _attr in ("polygon", "placed_polygon", "transformed_polygon",
                          "placed_geometry", "geometry"):
                _candidate_geom = getattr(pp, _attr, None)
                if _candidate_geom is not None:
                    placed_geom = _candidate_geom
                    break
            piece_id = str(getattr(piece, "piece_id", "")) or None
            source_id = None
            batch_id = None
            if piece is not None:
                for attr in ("source_scrap_id", "scrap_id", "source_id"):
                    value = getattr(piece, attr, None)
                    if value is not None:
                        source_id = str(value)
                        break
                for attr in ("batch_id", "source_batch_id", "batch_number"):
                    value = getattr(piece, attr, None)
                    if value is not None:
                        batch_id = str(value)
                        break
            try:
                kept_area = float(kept.area) if kept is not None and not kept.is_empty else 0.0
            except Exception:
                kept_area = 0.0
            conn.execute(
                """INSERT INTO gd_generation_placement_details
                   (run_id, target_id, scale_result_id, candidate_index,
                    placement_index, piece_id, source_id, batch_id,
                    source_geometry_wkt, placed_geometry_wkt, kept_geometry_wkt,
                    kept_area, placement_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, int(target_id), int(scale_result_id), int(candidate_index),
                 int(placement_index), piece_id, source_id, batch_id,
                 _geom_wkt(piece_geom),
                 _geom_wkt(placed_geom),
                 _geom_wkt(kept), kept_area,
                 _safe_json({
                     "placed_piece": vars(pp) if hasattr(pp, "__dict__") else {},
                     "source_piece": vars(piece) if piece is not None and hasattr(piece, "__dict__") else {},
                 })),
            )
    _save_parameter_snapshot(
        run_id, candidate_index, f"scale_{scale_index}",
        {k: v for k, v in scale_metrics.items() if k != "layout"}
    )
    return scale_result_id

def _begin_saved_run(run_id, prompt, mode, image_backend, inventory_source,
                     placement_mode, placement_mode_label, scale_min, scale_max,
                     scale_step):
    with _results_connection() as conn:
        conn.execute("""
            INSERT INTO gd_generation_runs
            (run_id, created_at, placement_mode, placement_mode_label, target_name,
             prompt, input_mode, image_backend, inventory_source, scale_min,
             scale_max, scale_step, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running')
        """, (run_id, _utc_now(), placement_mode, placement_mode_label,
              _target_name_from_prompt(prompt), prompt, mode, image_backend,
              inventory_source, float(scale_min), float(scale_max), float(scale_step)))

def _save_artifact(run_id, candidate_index, artifact_type, path, mime_type=None):
    """Snapshot an output into SQLite immediately, so later runs cannot replace it."""
    path = Path(path)
    if not path.is_file():
        return False
    try:
        payload = path.read_bytes()
        if mime_type is None:
            suffix = path.suffix.lower()
            mime_type = {
                ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".json": "application/json", ".dxf": "application/dxf",
                ".txt": "text/plain", ".svg": "image/svg+xml",
            }.get(suffix, "application/octet-stream")
        with _results_connection() as conn:
            conn.execute("""
                INSERT INTO gd_generation_artifacts
                (run_id, candidate_index, artifact_type, file_name, mime_type,
                 content, created_at, target_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, (
                    SELECT target_id FROM gd_generation_targets
                    WHERE run_id=? AND candidate_index=? LIMIT 1
                ))
            """, (run_id, int(candidate_index), artifact_type, path.name,
                  mime_type, sqlite3.Binary(payload), _utc_now(),
                  run_id, int(candidate_index)))
        return True
    except Exception as exc:
        print(f"Could not save artifact {path}: {exc}")
        return False

def _save_target_result(run_id, candidate_index, result, all_results, target_poly,
                        output_files, inventory=None, run_parameters=None,
                        inventory_source=None):
    """Save target metrics, all scale candidates, scrap snapshots and output artifacts."""
    layout = result.layout
    valid = bool(puzzle_is_valid(result))
    target_area = float(layout.target_polygon.area) if layout.target_polygon is not None else 0.0
    waste_area = float(getattr(layout, "total_waste_area", 0.0) or 0.0)
    cuts = int(getattr(layout, "total_cuts", 0) or 0)
    coverage = float(getattr(layout, "coverage_ratio", 0.0) or 0.0)
    zero_tol = max(1e-7, target_area * 1e-7)
    perfect = bool(
        layout.placement_mode == "fit_boundary"
        and valid
        and coverage >= FULL_PUZZLE_COVERAGE
        and cuts == 0
        and abs(waste_area) <= zero_tol
    )
    try:
        target_wkt = layout.target_polygon.wkt if layout.target_polygon is not None else None
    except Exception:
        target_wkt = None

    metrics = {
        "placement_mode": getattr(layout, "placement_mode", None),
        "score": float(result.score),
        "scale_factor": float(result.scale_factor),
        "coverage_ratio": coverage,
        "cuts": cuts,
        "waste_area": waste_area,
        "target_area": target_area,
        "valid": valid,
        "perfect_complete_fit": perfect,
        "all_scale_count": len(all_results or []),
        "target_polygon": _jsonable(layout.target_polygon),
        "remaining_target": _jsonable(getattr(layout, "remaining_target", None)),
        "layout_parameters": vars(layout) if hasattr(layout, "__dict__") else {},
    }
    with _results_connection() as conn:
        cur = conn.execute("""
            INSERT INTO gd_generation_targets
            (run_id, candidate_index, target_wkt, score, scale_factor, coverage,
             cuts, waste_area, target_area, valid_layout, perfect_complete_fit,
             metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_id, int(candidate_index), target_wkt, float(result.score),
              float(result.scale_factor), coverage, cuts, waste_area, target_area,
              int(valid), int(perfect), _safe_json(metrics)))
        target_id = cur.lastrowid

        # Keep the original placement table populated for compatibility.
        for pp in getattr(layout, "placed_pieces", []):
            kept = getattr(pp, "intersection_with_target", None)
            try:
                geom_wkt = kept.wkt if kept is not None and not kept.is_empty else None
                area = float(kept.area) if kept is not None and not kept.is_empty else 0.0
            except Exception:
                geom_wkt, area = None, None
            piece = getattr(pp, "piece", None)
            piece_id = str(getattr(piece, "piece_id", "")) or None
            source_id = None
            for attr in ("source_scrap_id", "scrap_id", "source_id", "batch_id",
                         "source_batch_id", "batch_number"):
                value = getattr(piece, attr, None) if piece is not None else None
                if value is not None:
                    source_id = str(value)
                    break
            conn.execute("""
                INSERT INTO gd_generation_placements
                (run_id, candidate_index, piece_id, source_id, geometry_wkt, area,
                 placement_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (run_id, int(candidate_index), piece_id, source_id, geom_wkt, area,
                  _safe_json({
                      "piece_id": piece_id, "source_id": source_id, "area": area,
                      "placed_piece": vars(pp) if hasattr(pp, "__dict__") else {},
                      "source_piece": vars(piece) if piece is not None and hasattr(piece, "__dict__") else {},
                  })))

    # Persist all inventory shapes available to this candidate, not just the used scraps.
    _save_inventory_snapshot(
        run_id, candidate_index, inventory or [], inventory_source
    )
    if run_parameters:
        _save_parameter_snapshot(run_id, candidate_index, "candidate", run_parameters)

    # Persist every scale result from Phase 2/4, including placements at each scale.
    for scale_index, scale_result in enumerate(all_results or [], start=1):
        _save_layout_details(run_id, target_id, candidate_index, scale_index, scale_result)

    for artifact_type, path in output_files:
        _save_artifact(run_id, candidate_index, artifact_type, path)

def _finish_saved_run(run_id, status="complete", error=None):
    with _results_connection() as conn:
        conn.execute("""
            UPDATE gd_generation_runs SET finished_at=?, status=?, error=?
            WHERE run_id=?
        """, (_utc_now(), status, error, run_id))


def _reconcile_finished_saved_runs():
    """Repair stale 'running' statuses only when all expected candidates were saved."""
    with _results_connection() as conn:
        running = conn.execute("""
            SELECT run_id, input_mode
              FROM gd_generation_runs
             WHERE status='running'
        """).fetchall()
        for run_id, input_mode in running:
            if input_mode == "Existing image":
                expected = 1
            else:
                # Read the requested image count from the existing parameter
                # snapshot. Older runs without this parameter retain the
                # historical default of three candidates.
                count_row = conn.execute(
                    """SELECT value_json
                         FROM gd_generation_parameters
                        WHERE run_id=? AND candidate_index IS NULL
                          AND phase='run_configuration'
                          AND parameter_name='num_images'
                        ORDER BY parameter_id DESC LIMIT 1""",
                    (run_id,),
                ).fetchone()
                try:
                    expected = max(1, min(10, int(json.loads(count_row[0])))) if count_row else 3
                except (TypeError, ValueError, json.JSONDecodeError):
                    expected = 3
            candidates = conn.execute("""
                SELECT t.candidate_index,
                       SUM(CASE WHEN a.artifact_type='winning_layout' THEN 1 ELSE 0 END)
                  FROM gd_generation_targets AS t
                  LEFT JOIN gd_generation_artifacts AS a
                    ON a.run_id=t.run_id AND a.candidate_index=t.candidate_index
                 WHERE t.run_id=?
                 GROUP BY t.candidate_index
                 ORDER BY t.candidate_index
            """, (run_id,)).fetchall()
            if len(candidates) >= expected and all(int(row[1] or 0) > 0 for row in candidates):
                latest_artifact = conn.execute(
                    "SELECT MAX(created_at) FROM gd_generation_artifacts WHERE run_id=?",
                    (run_id,),
                ).fetchone()[0]
                conn.execute("""
                    UPDATE gd_generation_runs
                       SET status='complete', finished_at=COALESCE(?, ?), error=NULL
                     WHERE run_id=? AND status='running'
                """, (latest_artifact, _utc_now(), run_id))


_reconcile_finished_saved_runs()


def get_best_saved_complete_fit():
    """Return the highest-scoring saved target that satisfies strict Complete Fit criteria.

    Intended for database/MCP use; it does not add UI or change generation.
    Returns a dict, or None if no saved result qualifies.
    """
    with _results_connection() as conn:
        row = conn.execute("""
            SELECT r.run_id, r.created_at, r.prompt, t.candidate_index,
                   t.score, t.scale_factor, t.coverage, t.cuts, t.waste_area,
                   t.target_area, t.metrics_json
            FROM gd_generation_runs AS r
            JOIN gd_generation_targets AS t ON t.run_id = r.run_id
            WHERE r.placement_mode = 'fit_boundary'
              AND r.status = 'complete'
              AND t.valid_layout = 1
              AND t.perfect_complete_fit = 1
              AND t.coverage >= ?
              AND t.cuts = 0
              AND ABS(t.waste_area) <= MAX(0.0000001, t.target_area * 0.0000001)
            ORDER BY t.score DESC, t.coverage DESC, t.waste_area ASC
            LIMIT 1
        """, (FULL_PUZZLE_COVERAGE,)).fetchone()
    if row is None:
        return None
    keys = ("run_id", "created_at", "prompt", "candidate_index", "score",
            "scale_factor", "coverage", "cuts", "waste_area", "target_area",
            "metrics_json")
    return dict(zip(keys, row))


def get_best_saved_complete_fit_candidate():
    """Return the best saved valid Complete Fit candidate, even if not perfect.

    This is a reporting/query helper only; it does not affect layout generation.
    Perfect results are always preferred. Otherwise, zero-cut/zero-waste valid
    layouts rank first, followed by coverage and fitness score.
    """
    with _results_connection() as conn:
        rows = conn.execute("""
            SELECT r.run_id, r.created_at, r.prompt, t.candidate_index,
                   t.score, t.scale_factor, t.coverage, t.cuts, t.waste_area,
                   t.target_area, t.valid_layout, t.perfect_complete_fit
            FROM gd_generation_runs AS r
            JOIN gd_generation_targets AS t ON t.run_id = r.run_id
            WHERE r.placement_mode = 'fit_boundary'
              AND r.status = 'complete'
            ORDER BY r.created_at DESC
        """).fetchall()
    if not rows:
        return None

    def rank(row):
        run_id, created_at, prompt, candidate_index, score, scale, coverage, cuts, waste, area, valid, perfect = row
        zero_tol = max(1e-7, float(area or 0.0) * 1e-7)
        zero_waste = abs(float(waste or 0.0)) <= zero_tol
        return (
            int(bool(perfect)),
            int(bool(valid)),
            int(bool(cuts == 0 and zero_waste)),
            float(coverage or 0.0),
            float(score or 0.0),
            -float(waste or 0.0),
        )

    winner = max((row for row in rows if bool(row[10])), key=rank, default=None)
    if winner is None:
        return None
    keys = ("run_id", "created_at", "prompt", "candidate_index", "score",
            "scale_factor", "coverage", "cuts", "waste_area", "target_area",
            "valid_layout", "perfect_complete_fit")
    return dict(zip(keys, winner))


def _get_saved_artifact(run_id, candidate_index, artifact_type):
    """Return the newest saved artifact bytes from SQLite, or None if absent."""
    if not run_id:
        return None
    try:
        with _results_connection() as conn:
            row = conn.execute("""
                SELECT file_name, mime_type, content
                FROM gd_generation_artifacts
                WHERE run_id=? AND candidate_index=? AND artifact_type=?
                ORDER BY artifact_id DESC LIMIT 1
            """, (run_id, int(candidate_index), artifact_type)).fetchone()
        if row:
            return {"file_name": row[0], "mime_type": row[1], "content": bytes(row[2])}
    except sqlite3.Error as exc:
        print(f"Could not retrieve saved artifact from SQLite: {exc}")
    return None



def get_generation_run_details(run_id):
    """Return one run and its relational children as plain dictionaries for MCP/CDE use."""
    with _results_connection() as conn:
        conn.row_factory = sqlite3.Row
        run = conn.execute(
            "SELECT * FROM gd_generation_runs WHERE run_id=?", (str(run_id),)
        ).fetchone()
        if run is None:
            return None
        targets = conn.execute(
            "SELECT * FROM gd_generation_targets WHERE run_id=? ORDER BY candidate_index",
            (str(run_id),),
        ).fetchall()
        result = dict(run)
        result["targets"] = []
        for target in targets:
            target_dict = dict(target)
            target_id = target_dict["target_id"]
            target_dict["scale_results"] = [
                dict(row) for row in conn.execute(
                    "SELECT * FROM gd_generation_scale_results WHERE target_id=? ORDER BY scale_index",
                    (target_id,),
                ).fetchall()
            ]
            target_dict["placements"] = [
                dict(row) for row in conn.execute(
                    "SELECT * FROM gd_generation_placement_details WHERE target_id=? ORDER BY scale_result_id, placement_index",
                    (target_id,),
                ).fetchall()
            ]
            target_dict["inventory"] = [
                dict(row) for row in conn.execute(
                    "SELECT * FROM gd_inventory_snapshots WHERE run_id=? AND candidate_index=? ORDER BY piece_id",
                    (str(run_id), target_dict["candidate_index"]),
                ).fetchall()
            ]
            target_dict["parameters"] = [
                dict(row) for row in conn.execute(
                    "SELECT * FROM gd_generation_parameters WHERE run_id=? AND candidate_index=? ORDER BY phase, parameter_name",
                    (str(run_id), target_dict["candidate_index"]),
                ).fetchall()
            ]
            result["targets"].append(target_dict)
        result["run_parameters"] = [
            dict(row) for row in conn.execute(
                "SELECT * FROM gd_generation_parameters WHERE run_id=? AND candidate_index IS NULL ORDER BY phase, parameter_name",
                (str(run_id),),
            ).fetchall()
        ]
        result["artifacts"] = [
            dict(row) for row in conn.execute(
                "SELECT artifact_id, target_id, candidate_index, artifact_type, file_name, mime_type, length(content) AS size_bytes, created_at FROM gd_generation_artifacts WHERE run_id=? ORDER BY artifact_id",
                (str(run_id),),
            ).fetchall()
        ]
        return result

def _show_saved_generation_history():
    """Show persistent history and compare all saved Complete Fit targets."""
    st.divider()
    st.header("Saved Generation History")
    st.caption(
        "Every run is saved separately by placement mode. Images and DXF files are "
        "stored inside generative_design_results_new.db; old runs are not replaced."
    )
    try:
        with _results_connection() as conn:
            runs = conn.execute("""
                SELECT r.run_id, r.created_at, r.placement_mode_label, r.placement_mode,
                       r.prompt, r.status, t.candidate_index, t.score, t.scale_factor,
                       t.coverage, t.cuts, t.waste_area, t.valid_layout,
                       t.perfect_complete_fit
                FROM gd_generation_runs r
                LEFT JOIN gd_generation_targets t ON t.run_id=r.run_id
                ORDER BY r.created_at DESC, t.candidate_index ASC
            """).fetchall()
            mode_rows = conn.execute("""
                SELECT DISTINCT placement_mode, placement_mode_label
                FROM gd_generation_runs ORDER BY placement_mode
            """).fetchall()
    except sqlite3.Error as exc:
        st.error(f"Could not read saved generation history: {exc}")
        return

    if not runs:
        st.info("No saved generations yet. Run the pipeline to create the first record.")
        return

    labels = ["All modes"] + [row[1] for row in mode_rows]
    selected_label = st.selectbox("Filter saved runs by placement mode", labels,
                                  key="saved_history_mode_filter")
    mode_map = {row[1]: row[0] for row in mode_rows}
    filtered = [r for r in runs if selected_label == "All modes" or r[3] == mode_map[selected_label]]
    st.write(f"Saved target results: **{len(filtered)}**")
    with st.expander("Compare Complete Fit targets", expanded=True):
        complete = [r for r in runs if r[3] == "fit_boundary" and r[6] is not None]
        perfect = [r for r in complete if bool(r[13])]
        if perfect:
            # Highest score among only the strict zero-cut/zero-waste complete fits.
            winner = max(perfect, key=lambda r: (float(r[7] or 0), float(r[8] or 0)))
            st.success(
                f"Best perfect Complete Fit: {winner[4] or 'Target'} — "
                f"coverage {float(winner[9] or 0)*100:.2f}%, cuts {winner[10]}, "
                f"waste {float(winner[11] or 0):.6g}, score {float(winner[7] or 0):.4f}"
            )
            st.caption(f"Run {winner[0]} · Candidate {winner[6]} · {winner[1]}")
        else:
            st.warning(
                "No saved Complete Fit target currently satisfies every strict condition: "
                "valid layout, full coverage, zero cuts, and zero waste. "
                "The closest results are still preserved below; none is falsely labelled perfect."
            )
        if complete:
            st.dataframe([{
                "Date": r[1], "Prompt": r[4] or "", "Run ID": r[0][:8],
                "Coverage %": round(float(r[9] or 0) * 100, 3),
                "Cuts": r[10], "Waste area": r[11], "Score": r[7],
                "Valid": bool(r[12]), "Perfect complete fit": bool(r[13]),
            } for r in complete], use_container_width=True, hide_index=True)

    choices = []
    for r in filtered:
        if r[6] is not None:
            short_prompt = (r[4] or "No prompt").replace("\n", " ")[:55]
            choices.append((f"{r[2]} | {r[1]} | {short_prompt} | candidate {r[6]} | {r[0][:8]}",
                            r[0], int(r[6])))
        else:
            choices.append((f"{r[2]} | {r[1]} | {r[4] or 'No prompt'} | {r[5]} | {r[0][:8]}",
                            r[0], None))
    if not choices:
        return
    chosen_label = st.selectbox("Open a saved run", [c[0] for c in choices],
                                key="saved_history_run")
    chosen = next(c for c in choices if c[0] == chosen_label)
    run_id, candidate_index = chosen[1], chosen[2]
    with _results_connection() as conn:
        run_info = conn.execute("""
            SELECT created_at, placement_mode_label, prompt, input_mode, image_backend,
                   inventory_source, status, scale_min, scale_max, scale_step
            FROM gd_generation_runs WHERE run_id=?
        """, (run_id,)).fetchone()
        if candidate_index is not None:
            target_info = conn.execute("""
                SELECT score, scale_factor, coverage, cuts, waste_area, valid_layout,
                       perfect_complete_fit, target_wkt, metrics_json
                FROM gd_generation_targets WHERE run_id=? AND candidate_index=?
            """, (run_id, candidate_index)).fetchone()
            artifacts = conn.execute("""
                SELECT artifact_type, file_name, mime_type, content
                FROM gd_generation_artifacts WHERE run_id=? AND candidate_index IN (0, ?)
                ORDER BY artifact_id
            """, (run_id, candidate_index)).fetchall()
        else:
            target_info = None
            artifacts = conn.execute("""
                SELECT artifact_type, file_name, mime_type, content
                FROM gd_generation_artifacts WHERE run_id=? ORDER BY artifact_id
            """, (run_id,)).fetchall()
    if run_info:
        st.markdown(f"**{run_info[1]}** · {run_info[0]} · Status: {run_info[6]}")
        st.write(f"Prompt: {run_info[2] or '(none)'}")
        st.caption(
            f"Input: {run_info[3]} · Backend: {run_info[4]} · Inventory: {run_info[5]} · "
            f"Scale range: {run_info[7]}–{run_info[8]} (step {run_info[9]})"
        )
    if target_info:
        score, scale, coverage, cuts, waste, valid, perfect_flag, target_wkt, metrics_json = target_info
        mcols = st.columns(5)
        mcols[0].metric("Coverage", f"{float(coverage or 0)*100:.2f}%")
        mcols[1].metric("Cuts", int(cuts or 0))
        mcols[2].metric("Waste area", f"{float(waste or 0):.6g}")
        mcols[3].metric("Score", f"{float(score or 0):.4f}")
        mcols[4].metric("Valid", "Yes" if valid else "No")
        if perfect_flag:
            st.success("This saved target meets the strict Complete Fit conditions.")
    if artifacts:
        st.markdown("**Saved images and files**")
        image_types = {"generated_image", "silhouette", "contour", "winning_layout",
                       "all_scales_layout", "clean_layout", "top3_clean_layout",
                       "score_curve", "cut_diagram"}
        seen = set()
        for artifact_type, file_name, mime_type, content in artifacts:
            dedupe = (artifact_type, file_name)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            if mime_type.startswith("image/") or artifact_type in image_types:
                st.markdown(f"**{artifact_type.replace('_', ' ').title()} — {file_name}**")
                st.image(bytes(content), use_container_width=True)
            st.download_button(
                f"Download {file_name}",
                data=bytes(content), file_name=file_name, mime=mime_type,
                key=f"saved_artifact_{run_id}_{candidate_index}_{artifact_type}_{file_name}"
            )
    else:
        st.info("This run has no saved artifacts associated with the selected target.")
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
        # SQLite only: no JSON / built-in fallback.
        return load_inventory_from_sqlite(
            BASE_DIR / "scrap_inventory.db", bounds=BOUNDS
        ) or []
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
    num_images = 1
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
        num_images = st.slider(
            "Number of images to generate",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            key="generation_image_count",
            help="Choose how many fresh image candidates to generate for this run.",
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
# Remove only per-candidate files from the previous run.
# SQLite history is stored separately and is deliberately not touched here.
# ---------------------------------------------------------------------------
def _clear_previous_candidate_outputs():
    """Clear generated candidate files so a smaller new run leaves no stale extras."""
    file_patterns = (
        re.compile(r"^(?:generated_raw|silhouette|contour_debug|output_layout|"
                   r"all_scales_layout|clean_layout|score_curve)_\d+\.png$"),
        re.compile(r"^top3_clean_layout_\d+_\d+\.png$"),
        re.compile(r"^best_layout_\d+\.dxf$"),
    )

    for path in BASE_DIR.iterdir():
        if not path.is_file():
            continue
        if any(pattern.fullmatch(path.name) for pattern in file_patterns):
            path.unlink()

    # These folders contain only per-candidate cut diagrams and JSON exports
    # produced by this pipeline (cuts_output_1, cuts_output_2, ...).
    cuts_dir_pattern = re.compile(r"^cuts_output_\d+$")
    for path in BASE_DIR.iterdir():
        if path.is_dir() and not path.is_symlink() and cuts_dir_pattern.fullmatch(path.name):
            shutil.rmtree(path)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(mode, prompt, uploaded_file, steps, num_images, scale_min, scale_max, scale_step):
    status = st.status("Running pipeline…", expanded=True)
    run_id = str(uuid.uuid4())
    st.session_state["active_generation_run_id"] = run_id
    _begin_saved_run(
        run_id, prompt, mode, image_backend, inventory_source, placement_mode,
        placement_mode_label, scale_min, scale_max, scale_step
    )
    _save_parameter_snapshot(run_id, None, "run_configuration", {
        "bounds": BOUNDS,
        "fitness_weights": FITNESS_W,
        "layout_kwargs": LAYOUT_KWARGS,
        "scale_min": scale_min,
        "scale_max": scale_max,
        "scale_step": scale_step,
        "input_mode": mode,
        "image_backend": image_backend,
        "inventory_source": inventory_source,
        "placement_mode": placement_mode,
        "placement_mode_label": placement_mode_label,
        "inference_steps": steps,
        "num_images": int(num_images) if mode == "SDXL-Turbo" else 1,
        "selected_scrap_ids": st.session_state.get("selected_scrap_ids", []),
        "full_puzzle_coverage_threshold": FULL_PUZZLE_COVERAGE,
        "contour_extraction": {"epsilon_factor": 0.008, "min_area_ratio": 0.015},
    })
    exported_dxf_paths = []
    # Load ScrapWMS inventory once per pipeline run when that source is selected.
    # The existing JSON/built-in inventory path is unchanged.
    wms_inventory = None
    if inventory_source == "ScrapWMS database":
        status.write("Loading ScrapWMS inventory…")
        wms_inventory = load_wms_inventory_pieces()
        if not wms_inventory:
            st.error("No valid available ScrapWMS scrap polygons were found in the database.")
            _finish_saved_run(run_id, "failed", "No valid ScrapWMS scrap polygons")
            return None
        st.info(f"Loaded {len(wms_inventory)} valid ScrapWMS scrap pieces.")
    # Remove stale candidate outputs from the previous run. Saved SQLite
    # artifacts/history are independent and are not modified by this cleanup.
    try:
        _clear_previous_candidate_outputs()
    except OSError as exc:
        message = f"Could not clear previous generated output files: {exc}"
        st.error(message)
        _finish_saved_run(run_id, "failed", message)
        return None

    # ── Phase 1 ──────────────────────────────────────────────────────────
    status.write("Phase 1 — silhouette extraction…")
    if mode == "Existing image":
        if uploaded_file is None:
            st.error("Please upload an image.")
            _finish_saved_run(run_id, "failed", "No image uploaded")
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
            _save_artifact(run_id, 0, "uploaded_input", img_path)
        finally:
            os.unlink(img_path)
    elif mode == "SDXL-Turbo" and image_backend == "online":
        # Online generation: FLUX on Cloudflare.  Produces the same files
        # (generated_raw_N.png, silhouette_N.png) and the same kind of
        # silhouette masks as the offline path below.
        status.write("Phase 1 — generating images online (FLUX)…")
        try:
            silhouettes = FluxOnlineGenerator(
                output_size=(512, 512),
                num_candidates=int(num_images),
            ).generate(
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
            _finish_saved_run(run_id, "failed", str(exc))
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
                        raw_output_path=str(BASE_DIR / "generated_raw"),
                        num_images=int(num_images),
                    )
            else:
                silhouettes = gen.generate(
                    prompt=prompt,
                    output_path=str(BASE_DIR / "silhouette"),
                    raw_output_path=str(BASE_DIR / "generated_raw"),
                    num_images=int(num_images),
                )
    if mode == "Existing image":
        silhouettes = [silhouette]
    status.write("Phase 1 — contour extraction...")
    results = []
    candidate_failures = []
    for idx, silhouette in enumerate(silhouettes):
        c_ext = ContourExtractor(
            epsilon_factor=0.008,
            min_area_ratio=0.015
        )
        target_poly, raw_contour = c_ext.extract(silhouette)
        candidate_no = idx + 1
        if target_poly is None:
            # Preserve Phase-1 images even when contour extraction fails.
            _save_artifact(
                run_id, candidate_no, "generated_image",
                BASE_DIR / f"generated_raw_{candidate_no}.png"
            )
            _save_artifact(
                run_id, candidate_no, "silhouette",
                BASE_DIR / f"silhouette_{candidate_no}.png"
            )
            candidate_failures.append(
                f"Candidate {candidate_no}: contour extraction did not produce a target polygon"
            )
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
            # SQLite only: no JSON / built-in fallback.
            inventory = load_inventory_from_sqlite(
                BASE_DIR / "scrap_inventory.db",
                bounds=BOUNDS,
            )
            if not inventory:
                st.error(
                    "No scrap pieces were loaded from scrap_inventory.db. "
                    "Check that the database exists next to app.py and contains "
                    "'Available' scraps."
                )
                _finish_saved_run(run_id, "failed", "No scrap pieces in scrap_inventory.db")
                return None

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
                _finish_saved_run(run_id, "failed", "Selected scrap shapes unavailable")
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
            candidate_failures.append(
                f"Candidate {candidate_no}: optimizer produced no best layout"
            )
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
        # Snapshot every output for this candidate into SQLite. Files are copied
        # as BLOBs now, before a later run reuses the same filenames.
        candidate_no = idx + 1
        candidate_files = [
            # Only associate generated_raw files with runs that generated them.
            # Existing-image mode stores the uploaded original as uploaded_input.
            *(
                [("generated_image", BASE_DIR / f"generated_raw_{candidate_no}.png")]
                if mode == "SDXL-Turbo"
                else []
            ),
            ("silhouette", BASE_DIR / f"silhouette_{candidate_no}.png"),
            ("contour", BASE_DIR / f"contour_debug_{candidate_no}.png"),
            ("winning_layout", BASE_DIR / f"output_layout_{candidate_no}.png"),
            ("all_scales_layout", BASE_DIR / f"all_scales_layout_{candidate_no}.png"),
            ("clean_layout", BASE_DIR / f"clean_layout_{candidate_no}.png"),
            ("score_curve", BASE_DIR / f"score_curve_{candidate_no}.png"),
            ("dxf", BASE_DIR / f"best_layout_{candidate_no}.dxf"),
        ]
        for rank in range(1, 4):
            candidate_files.append((
                "top3_clean_layout",
                BASE_DIR / f"top3_clean_layout_{candidate_no}_{rank}.png"
            ))
        cuts_dir = BASE_DIR / f"cuts_output_{candidate_no}"
        if cuts_dir.exists():
            for cut_file in sorted(cuts_dir.iterdir()):
                if cut_file.is_file() and cut_file.suffix.lower() in {".png", ".json", ".dxf"}:
                    artifact_type = (
                        "cut_diagram" if cut_file.suffix.lower() == ".png"
                        else "cut_metadata" if cut_file.suffix.lower() == ".json"
                        else "cut_dxf"
                    )
                    candidate_files.append((artifact_type, cut_file))
        _save_target_result(
            run_id, candidate_no, best, optimizer.all_results, target_poly,
            candidate_files,
            inventory=inventory,
            inventory_source=inventory_source,
            run_parameters={
                "target_polygon": target_poly,
                "raw_contour": raw_contour,
                "normalized_target_polygon": target_norm,
                "bounds": BOUNDS,
                "fitness_weights": FITNESS_W,
                "layout_kwargs": {**LAYOUT_KWARGS, "placement_mode": placement_mode},
                "scale_min": scale_min,
                "scale_max": scale_max,
                "scale_step": scale_step,
                "selected_scrap_ids": st.session_state.get("selected_scrap_ids", []),
                "candidate_index": candidate_no,
                "phase2_all_results_count": len(optimizer.all_results or []),
            },
        )
        results.append((best, selector, optimizer.all_results))
    status.update(
        label="Pipeline complete!",
        state="complete"
    )
    st.session_state["exported_dxf_paths"] = exported_dxf_paths
    final_status = "complete" if results else "no_valid_target"
    final_error = "; ".join(candidate_failures) if candidate_failures else None
    _finish_saved_run(run_id, final_status, final_error)
    return results


def _complete_fit_candidate_rank(row):
    """Rank one saved Complete Fit candidate.

    row = (candidate_index, score, scale_factor, coverage, cuts,
           waste_area, target_area, valid_layout, perfect_complete_fit)
    Perfect fits come first, then valid layouts, then zero-cut/zero-waste,
    then higher coverage, higher fitness score and lower waste.
    """
    (_candidate, score, scale, coverage, cuts, waste, area, valid, perfect) = row
    zero_tol = max(1e-7, float(area or 0.0) * 1e-7)
    zero_waste = abs(float(waste or 0.0)) <= zero_tol
    return (
        int(bool(perfect)),
        int(bool(valid)),
        int(int(cuts or 0) == 0 and zero_waste),
        float(coverage or 0.0),
        float(score or 0.0),
        -float(waste or 0.0),
    )


def _complete_fit_status_text(winner):
    best_cuts = int(winner[4] or 0)
    best_waste = float(winner[5] or 0.0)
    if bool(winner[8]):
        return "Perfect Complete Fit"
    if bool(winner[7]) and best_cuts == 0 and abs(best_waste) <= max(
        1e-7, float(winner[6] or 0.0) * 1e-7
    ):
        return "Best valid zero-cut / zero-waste fit"
    if bool(winner[7]):
        return "Best valid fit"
    return "Best available candidate (layout validity needs review)"


def _get_saved_artifacts_bulk(run_id, artifact_types):
    """Load the newest saved artifact of each type for every candidate of a run
    with ONE query.  Returns {(candidate_index, artifact_type): artifact_dict}."""
    found = {}
    if not run_id:
        return found
    placeholders = ",".join("?" for _ in artifact_types)
    try:
        with _results_connection() as conn:
            rows = conn.execute(
                f"""SELECT candidate_index, artifact_type, file_name, mime_type, content
                      FROM gd_generation_artifacts
                     WHERE run_id=? AND artifact_type IN ({placeholders})
                     ORDER BY artifact_id""",
                (run_id, *artifact_types),
            ).fetchall()
        for cand, a_type, file_name, mime_type, content in rows:
            found[(int(cand), a_type)] = {
                "file_name": file_name,
                "mime_type": mime_type,
                "content": bytes(content),
            }
    except sqlite3.Error as exc:
        print(f"Could not retrieve saved artifacts from SQLite: {exc}")
    return found


def _render_preferred_candidates_summary(placement_mode_filter):
    """Show the candidates the user selected as preferred for ONE placement mode
    only (Large Fit, Near Fit or Complete Fit), one by one, newest first.

    The current mode only ever shows its own preferred candidates; selections
    made in the other two modes are not shown here.
    For each selected candidate: its generated image, its all-scale layouts and
    its output (winning) layout.  Display only; nothing is generated, ranked or
    saved here.
    """
    if not placement_mode_filter:
        return
    mode_title = {
        "cut_large": "Large Fit",
        "cut_near_fit": "Near Fit",
        "fit_boundary": "Complete Fit",
    }.get(placement_mode_filter, str(placement_mode_filter))
    try:
        with _results_connection() as conn:
            rows = conn.execute("""
                SELECT p.run_id, p.candidate_index, p.updated_at,
                       COALESCE(r.target_name, 'Target'), r.placement_mode_label,
                       r.created_at, t.coverage, t.cuts, t.scale_factor, t.score
                  FROM gd_generation_preferences AS p
                  JOIN gd_generation_runs AS r ON r.run_id = p.run_id
                  LEFT JOIN gd_generation_targets AS t
                    ON t.run_id = p.run_id AND t.candidate_index = p.candidate_index
                 WHERE p.preference_key LIKE 'preferred_candidate:%'
                   AND r.placement_mode = ?
                 ORDER BY p.updated_at DESC
            """, (placement_mode_filter,)).fetchall()
    except sqlite3.Error as exc:
        print(f"Could not read preferred candidates: {exc}")
        return
    if not rows:
        return

    st.divider()
    st.header(f"⭐ Your Preferred Candidates — {mode_title}")
    st.caption(
        f"Candidates you selected as preferred in {mode_title} mode, "
        "newest selection first."
    )
    for (run_id, candidate_index, updated_at, target_name, mode_label, created_at,
         coverage, cuts, scale_factor, score) in rows:
        ci = int(candidate_index)
        st.subheader(f"{target_name} — Candidate {ci}")
        details = f"{mode_label} · generated {created_at} · selected {updated_at}"
        if coverage is not None:
            details += (
                f" · Coverage {float(coverage or 0.0) * 100:.2f}%"
                f" · Cuts {int(cuts or 0)}"
                f" · Scale {float(scale_factor or 0.0) * 100:.0f}%"
                f" · Score {float(score or 0.0):.4f}"
            )
        st.caption(details)

        arts = _get_saved_artifacts_bulk(
            run_id,
            ("generated_image", "uploaded_input", "silhouette",
             "all_scales_layout", "winning_layout"),
        )
        generated = (
            arts.get((ci, "generated_image"))
            or arts.get((0, "uploaded_input"))
            or arts.get((ci, "uploaded_input"))
            or arts.get((ci, "silhouette"))
        )
        columns = st.columns(3)
        with columns[0]:
            st.markdown("**Generated image**")
            if generated:
                st.image(generated["content"], use_container_width=True)
            else:
                st.info("Generated image was not saved.")
        with columns[1]:
            st.markdown("**All scale layouts**")
            scales_artifact = arts.get((ci, "all_scales_layout"))
            if scales_artifact:
                st.image(scales_artifact["content"], use_container_width=True)
            else:
                st.caption("All-scale layout image is unavailable.")
        with columns[2]:
            st.markdown("**Output layout**")
            layout_artifact = arts.get((ci, "winning_layout"))
            if layout_artifact:
                st.image(layout_artifact["content"], use_container_width=True)
            else:
                st.caption("Output layout image is unavailable.")
    st.divider()


def _render_complete_fit_group(group, heading):
    """Render ONE generated object in aligned rows, one column per candidate:

        row 1  generated target image (Candidate 1 | 2 | 3)
        row 2  Complete Fit placement
        row 3  all-scale layouts (top-3 scales)
        row 4  metrics + best-candidate badge
        row 5  DXF downloads
        then the object's best candidate summary.
    Heavy extras (clean layout, score graph, per-piece cuts) are loaded only
    when requested, so the page never floods the browser with images.
    """
    run_id = group["run_id"]
    created_at = group["created_at"]
    target_name = group["target_name"]
    candidates = group["candidates"]
    winner = group["winner"]
    winner_index = int(winner[0])
    preferred_index = _get_preferred_candidate(run_id)

    st.subheader(heading)
    st.caption(f"Generated {created_at}")

    arts = _get_saved_artifacts_bulk(
        run_id,
        ("generated_image", "uploaded_input", "silhouette",
         "winning_layout", "all_scales_layout", "dxf"),
    )
    count = max(len(candidates), 1)

    def _row():
        return st.columns(count)

    # Row 1 — generated target images.
    st.markdown("**Generated images**")
    cols = _row()
    for col, cand in zip(cols, candidates):
        ci = int(cand[0])
        with col:
            st.markdown(f"Candidate {ci}")
            generated = (
                arts.get((ci, "generated_image"))
                or arts.get((0, "uploaded_input"))
                or arts.get((ci, "uploaded_input"))
                or arts.get((ci, "silhouette"))
            )
            if generated:
                st.image(generated["content"], use_container_width=True)
            else:
                st.info("Generated image was not saved.")

    # Row 2 — Complete Fit placement.
    st.markdown("**Complete Fit placement**")
    cols = _row()
    for col, cand in zip(cols, candidates):
        ci = int(cand[0])
        with col:
            st.caption(f"Candidate {ci}")
            layout_artifact = arts.get((ci, "winning_layout"))
            if layout_artifact:
                st.image(layout_artifact["content"], use_container_width=True)
            else:
                st.warning("Complete Fit layout image is unavailable.")

    # Row 3 — all-scale layouts.
    st.markdown("**All scale layouts**")
    cols = _row()
    for col, cand in zip(cols, candidates):
        ci = int(cand[0])
        with col:
            st.caption(f"Candidate {ci}")
            scales_artifact = arts.get((ci, "all_scales_layout"))
            if scales_artifact:
                st.image(scales_artifact["content"], use_container_width=True)
            else:
                st.caption("All-scale layout image is unavailable.")

    # Row 4 — metrics per candidate.
    st.markdown("**Results**")
    cols = _row()
    for col, cand in zip(cols, candidates):
        (candidate_index, score, scale_factor, coverage, cuts,
         waste_area, target_area, valid, perfect) = cand
        with col:
            st.markdown(f"Candidate {int(candidate_index)}")
            st.metric("Coverage", f"{float(coverage or 0.0) * 100:.2f}%")
            small_metrics = st.columns(2)
            small_metrics[0].metric("Cuts", int(cuts or 0))
            small_metrics[1].metric("Scale", f"{float(scale_factor or 0.0) * 100:.0f}%")
            st.caption(
                f"Score {float(score or 0.0):.4f} · "
                f"Waste {float(waste_area or 0.0):.4g}"
            )
            if int(candidate_index) == winner_index:
                st.success(f"Best candidate for {target_name}")
            elif not valid:
                st.warning("Invalid layout")
            if int(candidate_index) == preferred_index:
                st.info("Your preferred candidate")
            button_label = (
                "Selected as Preferred"
                if int(candidate_index) == preferred_index
                else "Select as Preferred"
            )
            if st.button(
                button_label,
                key=f"preferred_{run_id}_{int(candidate_index)}",
                use_container_width=True,
                disabled=(int(candidate_index) == preferred_index),
            ):
                _save_preferred_candidate(run_id, int(candidate_index))
                st.rerun()

    # Row 5 — DXF downloads.
    st.markdown("**DXF files**")
    cols = _row()
    for col, cand in zip(cols, candidates):
        ci = int(cand[0])
        with col:
            dxf = arts.get((ci, "dxf"))
            if dxf:
                st.download_button(
                    f"Download Candidate {ci} DXF",
                    data=dxf["content"],
                    file_name=dxf["file_name"],
                    mime=dxf["mime_type"] or "application/dxf",
                    key=f"group_dxf_{run_id}_{ci}",
                    on_click="ignore",
                    use_container_width=True,
                )
            else:
                st.caption(f"DXF is not available for Candidate {ci}.")

    # Winner summary after the complete three-candidate comparison.
    best_score = float(winner[1] or 0.0)
    best_coverage = float(winner[3] or 0.0) * 100.0
    best_cuts = int(winner[4] or 0)
    best_waste = float(winner[5] or 0.0)
    st.markdown(f"**Best Complete Fit for {target_name}: Candidate {winner_index}**")
    st.info(
        f"{_complete_fit_status_text(winner)} · Coverage {best_coverage:.2f}% · "
        f"Cuts {best_cuts} · Waste {best_waste:.4g} · Score {best_score:.4f}"
    )

    # Optional heavy extras, loaded only on request.
    if st.checkbox(
        f"Show additional files for {target_name} (clean layout, score graph, per-piece cuts)",
        key=f"cf_extra_{run_id}",
    ):
        extras = _get_saved_artifacts_bulk(
            run_id, ("clean_layout", "score_curve", "contour")
        )
        for cand in candidates:
            ci = int(cand[0])
            with st.expander(f"Candidate {ci} additional files", expanded=False):
                for artifact_type, label in (
                    ("clean_layout", "Clean scrap layout"),
                    ("score_curve", "Fitness score graph"),
                    ("contour", "Detected contour"),
                ):
                    artifact = extras.get((ci, artifact_type))
                    if artifact:
                        st.markdown(f"**{label}**")
                        if (artifact["mime_type"] or "").startswith("image/"):
                            st.image(artifact["content"], use_container_width=True)
                        st.download_button(
                            f"Download {artifact['file_name']}",
                            data=artifact["content"],
                            file_name=artifact["file_name"],
                            mime=artifact["mime_type"] or "application/octet-stream",
                            key=f"group_extra_{run_id}_{ci}_{artifact_type}",
                            on_click="ignore",
                        )
                with _results_connection() as conn:
                    cut_files = conn.execute("""
                        SELECT artifact_type, file_name, mime_type, content
                          FROM gd_generation_artifacts
                         WHERE run_id=? AND candidate_index=?
                           AND artifact_type IN ('cut_diagram','cut_metadata','cut_dxf')
                         ORDER BY artifact_type, file_name, artifact_id
                    """, (run_id, ci)).fetchall()
                if not cut_files:
                    st.caption("No per-piece cut files were saved.")
                for artifact_type, file_name, mime_type, content in cut_files:
                    payload = bytes(content)
                    if artifact_type == "cut_diagram" or (mime_type or "").startswith("image/"):
                        st.image(payload, use_container_width=True)
                    st.download_button(
                        f"Download {file_name}",
                        data=payload,
                        file_name=file_name,
                        mime=mime_type or "application/octet-stream",
                        key=f"group_cut_{run_id}_{ci}_{file_name}",
                        on_click="ignore",
                    )
    st.divider()


def _render_saved_complete_fit_groups():
    """Complete Fit results, in this order:

    1. The object that was JUST generated: its three candidates (generated
       image, placement, all scale layouts, DXF) in aligned columns.
    2. The best Complete Fit among ALL generated objects: banner + ranking table.
    3. That best object's full group.
    4. Every remaining object, best to least best.
    """
    with _results_connection() as conn:
        runs = conn.execute("""
            SELECT run_id, created_at, COALESCE(target_name, 'Target') AS target_name
              FROM gd_generation_runs
             WHERE placement_mode='fit_boundary' AND status='complete'
             ORDER BY created_at DESC
        """).fetchall()

        groups = []
        for run_id, created_at, target_name in runs:
            candidates = conn.execute("""
                SELECT candidate_index, score, scale_factor, coverage, cuts,
                       waste_area, target_area, valid_layout, perfect_complete_fit
                  FROM gd_generation_targets
                 WHERE run_id=?
                 ORDER BY candidate_index
            """, (run_id,)).fetchall()
            if not candidates:
                continue
            winner = max(candidates, key=_complete_fit_candidate_rank)
            groups.append({
                "run_id": run_id,
                "created_at": created_at,
                "target_name": str(target_name or "Target"),
                "candidates": candidates,
                "winner": winner,
            })

    if not groups:
        return

    # Best object first; equal ranks keep newest first (stable sort).
    ranked = sorted(
        groups, key=lambda g: _complete_fit_candidate_rank(g["winner"]), reverse=True
    )
    overall = ranked[0]
    overall_winner = overall["winner"]
    active_run_id = st.session_state.get("active_generation_run_id")
    active_group = next((g for g in groups if g["run_id"] == active_run_id), None)

    st.divider()
    st.header("Complete Fit Results")

    # 1) The object that was just generated comes first.
    if active_group is not None:
        suffix = (
            " — also the best Complete Fit among all objects"
            if active_group is overall else ""
        )
        _render_complete_fit_group(
            active_group, f"✅ Just generated: {active_group['target_name']}{suffix}"
        )

    # 2) Best among all generated objects: banner + ranking table.
    st.header("Best Complete Fit among all generated objects")
    st.success(
        f"🏆 Best Complete Fit: {overall['target_name']} "
        f"(Candidate {int(overall_winner[0])})"
    )
    st.info(
        f"{_complete_fit_status_text(overall_winner)} · "
        f"Coverage {float(overall_winner[3] or 0.0) * 100:.2f}% · "
        f"Cuts {int(overall_winner[4] or 0)} · "
        f"Waste {float(overall_winner[5] or 0.0):.4g} · "
        f"Score {float(overall_winner[1] or 0.0):.4f}"
    )
    if not bool(overall_winner[8]):
        st.caption(
            "No generated object reached a strict perfect Complete Fit "
            "(100% coverage, zero cuts, zero waste), so the best object is the "
            "valid one with the highest coverage."
        )
    if len(ranked) > 1:
        st.dataframe([{
            "Rank": i + 1,
            "Object": g["target_name"],
            "Best candidate": int(g["winner"][0]),
            "Coverage %": round(float(g["winner"][3] or 0.0) * 100, 2),
            "Cuts": int(g["winner"][4] or 0),
            "Score": round(float(g["winner"][1] or 0.0), 4),
            "Generated": g["created_at"],
        } for i, g in enumerate(ranked)], use_container_width=True, hide_index=True)

    # 3) The best object's full group (skipped if it was already shown above).
    if overall is not active_group:
        _render_complete_fit_group(
            overall, f"🏆 {overall['target_name']} — Best Complete Fit among all generated objects"
        )

    # 4) Everything else, best to least best.
    for position, group in enumerate(ranked, start=1):
        if group is overall or group is active_group:
            continue
        _render_complete_fit_group(group, f"#{position} · {group['target_name']}")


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
    try:
        results = run_pipeline(
            mode,
            generation_prompt,
            uploaded_file,
            steps,
            num_images,
            scale_min,
            scale_max,
            scale_step
        )
        st.session_state["pipeline_results"] = results
    except Exception as exc:
        failed_run_id = st.session_state.get("active_generation_run_id")
        if failed_run_id:
            try:
                _finish_saved_run(failed_run_id, "failed", str(exc))
            except Exception as db_exc:
                print(f"Could not mark generation run as failed: {db_exc}")
        st.error(f"Pipeline failed: {exc}")
        raise
# Restore results after Streamlit reruns
results = st.session_state.get("pipeline_results", None)
if results:
    active_run_id = st.session_state.get("active_generation_run_id")
    active_mode = None
    if active_run_id:
        with _results_connection() as conn:
            mode_row = conn.execute(
                "SELECT placement_mode FROM gd_generation_runs WHERE run_id=?",
                (active_run_id,),
            ).fetchone()
            active_mode = mode_row[0] if mode_row else None

    # Selected (preferred) candidates of the CURRENT placement mode only are
    # shown first, above the results.
    _render_preferred_candidates_summary(active_mode)

    if active_mode == "fit_boundary":
        _render_saved_complete_fit_groups()
    else:
        # Preserve the existing Candidate/DXF output for Large Fit and Near Fit.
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
            preferred_index = _get_preferred_candidate(active_run_id)
            if preferred_index == idx + 1:
                st.info("Your preferred candidate")
            if st.button(
                "Selected as Preferred" if preferred_index == idx + 1 else "Select as Preferred",
                key=f"preferred_{active_run_id}_{idx + 1}",
                disabled=(preferred_index == idx + 1),
            ):
                _save_preferred_candidate(active_run_id, idx + 1)
                st.rerun()
            saved_dxf = _get_saved_artifact(active_run_id, idx + 1, "dxf")
            candidate_dxf = BASE_DIR / f"best_layout_{idx + 1}.dxf"
            if saved_dxf is not None:
                st.download_button(
                    f"Download Candidate {idx + 1} DXF",
                    data=saved_dxf["content"],
                    file_name=saved_dxf["file_name"],
                    mime=saved_dxf["mime_type"] or "application/dxf",
                    key=f"candidate_dxf_{idx + 1}",
                    on_click="ignore",
                )
            elif candidate_dxf.exists():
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
_active_complete_fit = False
_active_run_id_for_outputs = st.session_state.get("active_generation_run_id")
if _active_run_id_for_outputs:
    with _results_connection() as conn:
        _active_mode_row = conn.execute(
            "SELECT placement_mode FROM gd_generation_runs WHERE run_id=?",
            (_active_run_id_for_outputs,),
        ).fetchone()
        _active_complete_fit = bool(_active_mode_row and _active_mode_row[0] == "fit_boundary")

if not _active_complete_fit:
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

    # Generation history is intentionally not rendered in the Streamlit UI.
    # Saved metadata, placements, images, and DXF/cut artifacts remain in SQLite.
    # Mode-specific views and get_best_saved_complete_fit() support future MCP queries.