"""Central configuration: folders and settings.

Every value can be overridden with an environment variable or a `.env` file
placed in the project root (see `.env.example`).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE per line), so no extra dependency is needed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")

# ------------------------------------------------------------------ folders
DATA_DIR = Path(os.getenv("DOCUMIND_DATA_DIR", BASE_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"              # original datasets (FATURA...), never modified
INTERIM_DIR = DATA_DIR / "interim"      # OCR cache, can be deleted at any time
PROCESSED_DIR = DATA_DIR / "processed"  # corpus ready for training (OCR words + labels)
TOY_DIR = DATA_DIR / "toy"              # tiny fake dataset to test the pipeline
OCR_CACHE_DIR = INTERIM_DIR / "ocr_cache"
CORPUS_PATH = PROCESSED_DIR / "corpus.jsonl"

MODELS_DIR = Path(os.getenv("DOCUMIND_MODELS_DIR", BASE_DIR / "models"))
REPORTS_DIR = Path(os.getenv("DOCUMIND_REPORTS_DIR", BASE_DIR / "reports"))

# ---------------------------------------------------------------------- OCR
# Windows example: C:\Program Files\Tesseract-OCR\tesseract.exe
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
# Default "eng+fra": English and French documents are both read (Tesseract picks the best language word by word, so a French
# invoice is no longer read with the English model only, which garbles or drops the accented words and the French labels).
# Both .traineddata files must be installed with Tesseract; a missing one is skipped with a warning (see ocr/engine.py).
# Arabic: add "ara" (OCR_LANG=eng+fra+ara). Each extra language makes the OCR a little slower.
OCR_LANG = os.getenv("OCR_LANG", "eng+fra")
# 6 = one uniform block of text, 11 = sparse text. Try both on your own documents.
OCR_PSM = int(os.getenv("OCR_PSM", "6"))
# Small text is enlarged before Tesseract reads it (it reads best when a capital letter is ~24 px high; a small image or a small
# photo of a ticket has letters of 6-10 px, which it misreads or does not see). OCR_UPSCALE=off turns this off.
OCR_UPSCALE = os.getenv("OCR_UPSCALE", "on").lower() not in ("off", "0", "false", "no")
OCR_TEXT_PX = int(os.getenv("OCR_TEXT_PX", "24"))        # the letter height the enlargement aims at

# ------------------------------------------------------------------ database
# PostgreSQL holds the accounts, the sessions and the history of every reading (the scanned files stay in data/scans/).
# Format: postgresql://USER:PASSWORD@HOST:PORT/DATABASE   (the docker-compose.yml of the project starts a matching server)
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://documind:documind@localhost:5432/documind")

# ---------------------------------------------------------------- model / API
BACKGROUND_LABEL = "O"          # words that belong to no annotated field
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
PDF_DPI = int(os.getenv("PDF_DPI", "200"))
