"""Shows what the OCR and the item reader do with the synthetic ruled invoice of tests/unit/test_invoice_fields_checks.py (the test whose third amount comes out wrong on some machines).
    python scripts/diagnose_ruled_table.py            -> prints the Tesseract version, the font used, the OCR words of the 3 rows, the items read and the repairs applied.
Send the whole output when that test fails: it is what tells the OCR (Tesseract build, font) from the item reader."""
from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "unit"))

import numpy as np                                                   # noqa: E402
import pytesseract                                                   # noqa: E402
from make_ruled_invoice import ROWS, font, make                      # noqa: E402

from documind.inference import invoice_yolo                          # noqa: E402
from documind.inference.extractor import FieldExtractor              # noqa: E402
from documind.ocr import run_ocr                                     # noqa: E402


class FakeDetector:                                                  # no YOLO model: the item table is read from the OCR words alone, as in the test
    names = {0: "NUMBER"}
    overrides = {"imgsz": 1280}

    def predict(self, *a, **k):
        return [type("R", (), {"boxes": []})()]


def main() -> None:
    print("Tesseract:", pytesseract.get_tesseract_version(), "| font file:", getattr(font(20), "path", "default bitmap font"))
    invoice_yolo.model_available = lambda path=None: True
    invoice_yolo.load_model = lambda path=None: FakeDetector()
    for framed in (False, True):
        img = make(page_border=framed)
        buf = io.BytesIO(); img.save(buf, "PNG")
        print(f"\n=== page border: {framed} ===")
        words = run_ocr(np.array(img.convert("L")), lang="eng", psm=6)
        print("OCR words between the table rows (y 365-575), left to right, top to bottom:")
        rows: dict[int, list] = {}
        for w in words:
            if 365 <= w["y0"] <= 575:
                rows.setdefault(round(w["y0"] / 25), []).append(w)
        for k in sorted(rows):
            print("  ", " | ".join(f'{w["text"]}@{round(w["x0"])}' for w in sorted(rows[k], key=lambda w: w["x0"])))
        r = FieldExtractor(lang="eng", psm=6).extract_bytes(buf.getvalue(), "inv.png")
        print("expected amounts:", [row[-1] for row in ROWS])
        for it in r["items"]:
            print("  item:", {k: v for k, v in it.items() if k in ("description", "qty", "unit_price", "vat_rate", "vat_amount", "amount")})
        print("  repairs / warnings:", [w.get("message", w) for w in r.get("warnings", [])])
        print("  other result keys with 'repair' or 'calc':", {k: v for k, v in r.items() if "repair" in k or "calc" in k})


if __name__ == "__main__":
    main()
