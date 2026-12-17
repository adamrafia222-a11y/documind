"""What does DocuMind read on the amount in words of a cheque, and what are the other readings of the recognizers?

    python scripts/diagnose_cheque_words.py "C:\\path\\to\\cheque.png"

Prints the figures, the words, the number each one means, the warnings, and the next-best readings of the handwriting models for the box of the amount in words
(the ones `reconcile_amounts` tries when the figures and the words disagree). Send this output when the amounts still differ.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from documind.inference import cheques  # noqa: E402
from documind.inference.contract_text import english_words_to_number  # noqa: E402


def value_of(text: str):
    w = cheques.words_to_number(text) or english_words_to_number(text)
    return f"{w[0] + w[1] / 100:,.2f} {w[2]}".strip() if w else "(not understood)"


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])
    data = path.read_bytes()
    res = cheques.extract_cheque_bytes(data, path.name)
    row = res["row"]
    print("\n=== result ===")
    print("AMOUNT (figures) :", row["AMOUNT"], row["CURRENCY"])
    print("AMOUNT_WORDS     :", repr(row["AMOUNT_WORDS"]), "->", value_of(row["AMOUNT_WORDS"]))
    print("AMOUNT_CHECK     :", row["AMOUNT_CHECK"])
    for w in res["warnings"]:
        print(f"warning [{w['code']}]: {w['message']}")

    print("\n=== fields ===")
    for f in res["fields"]:
        print(f"{f['label']:13} {f.get('source', ''):9} conf={f['confidence']:<5} {f['text']!r}")

    aw = next((f for f in res["fields"] if f["label"] == cheques.FIELD_LABELS["amount_words"]), None)
    if aw is None:
        print("\nThe amount in words was not found on the page.")
        return
    img = Image.open(io.BytesIO(data)).convert("RGB")
    x0, y0, x1, y1 = aw["bbox"]
    crop = img.crop((max(0, int(x0) - 3), max(0, int(y0) - 3), min(img.width, int(x1) + 4), min(img.height, int(y1) + 4)))
    crop.save(path.with_name(path.stem + "_amount_words_crop.png"))
    print(f"\n=== box of the amount in words: {[round(v) for v in aw['bbox']]} (saved next to the cheque as *_amount_words_crop.png) ===")

    from documind.ocr import handwriting, trocr
    for name, getter in (("handwriting", handwriting.get_engine), ("trocr", trocr.get_engine)):
        try:
            engine = getter()
        except Exception as exc:                                               # a recognizer that cannot load is a finding too
            print(f"{name}: cannot load ({type(exc).__name__}: {str(exc)[:120]})")
            continue
        if engine is None:
            print(f"{name}: not available")
            continue
        for i, t in enumerate(handwriting.safe_nbest(engine, crop, 5, name), 1):
            print(f"{name} #{i}: {t!r} -> {value_of(t)}")


if __name__ == "__main__":
    main()
