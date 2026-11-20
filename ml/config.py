"""Paths and settings shared by every ML script.

Data is built by the data pipeline (data_pipeline/run_all.sh) into data_pipeline/data/.
Set OVERRULED_DATA to point somewhere else.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("OVERRULED_DATA", ROOT / "data_pipeline" / "data"))
LABELING = ROOT / "data_pipeline" / "labeling"
OUT = ROOT / "ml" / "outputs"          # models, predictions, metrics (not in git)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# The 6 treatment labels, lowest to highest use of the dissent.
# Same strings as data_pipeline/labeling/agreement.py.
LABELS = ["not_about_this_dissent", "cited", "cited_to_reject", "favorable", "relied_on", "adopted"]
