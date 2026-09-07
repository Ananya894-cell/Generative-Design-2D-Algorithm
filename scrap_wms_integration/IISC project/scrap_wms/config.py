"""
config.py
Global configuration for ScrapWMS
"""

from pathlib import Path

# ==========================================================
# APPLICATION INFORMATION
# ==========================================================
APP_NAME = "ScrapWMS"
APP_VERSION = "1.0.0"

# ==========================================================
# PROJECT PATHS
# ==========================================================

# Root folder of ScrapWMS
PROJECT_ROOT = Path(__file__).resolve().parent

# Root folder of the IISC Project
PROJECT_BASE = PROJECT_ROOT.parent

# Existing SQLite database (created by the vision pipeline)
DATABASE_PATH = PROJECT_BASE / "scrap_inventory.db"

# Vision pipeline output folder
OUTPUT_FOLDER = PROJECT_BASE / "output"