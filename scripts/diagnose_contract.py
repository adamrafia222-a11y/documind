"""Shows, step by step, how a contract is read: which fixes are in the code that runs, what the DETECTOR found (class, confidence, box), what the OCR read in each box,
what the TEXT reading found, and what the final result and warnings are.
    python scripts/diagnose_contract.py contract.png
Send the whole output when a contract is read wrong: it says whether the detector missed a box, the OCR misread it, or a check is wrong. It writes nothing."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from documind.inference import contract_text, contracts                 # noqa: E402
from documind.inference.cheques import parse_amount                       # noqa: E402
from documind.inference.receipts import _open_receipt_image               # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[1])
    print("code in use :", Path(contracts.__file__).resolve())
    print("has the fixes: amount '20.000 MAD' ->", parse_amount("20.000 MAD"), "(20000.0 expected) | amount chooser:", hasattr(contracts, "_choose_amount_reading"),
          "| signature split:", hasattr(contracts, "_split_signatures"), "| ink signatures:", hasattr(contract_text, "_ink_signatures"))
    img, _ = _open_receipt_image(path.read_bytes(), path.name)
    print("picture      :", img.size)

    dets = []
    try:
        model = contracts.load_model()
        r = model.predict(img, imgsz=int(model.overrides.get("imgsz", 1280)), conf=0.25, verbose=False)[0]
        dets = [(model.names[int(b.cls)], b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]
    except SystemExit as exc:
        print("detector     : not available:", str(exc)[:120])
    print("\nDETECTOR found", len(dets), "boxes:")
    for name, xyxy, conf in sorted(dets, key=lambda d: (d[0], d[1][1])):
        print(f"  {name:20s} conf {conf:.2f}  box {[round(v) for v in xyxy]}")
    missing = [k for k in contracts.FIELD_LABELS if k not in {d[0] for d in dets}]
    print("  not found by the detector:", ", ".join(missing) or "-")

    got = contracts.fields_from_boxes(img, dets, None, None)
    print("\nOCR of each detector box (raw text -> what it is parsed as):")
    for k, f in got.items():
        extra = f"  -> {parse_amount(f['raw_text'])}" if k in ("amount", "monthly_payment") else ""
        print(f"  {k:20s} {f['raw_text']!r}{extra}")

    text = contract_text.read_contract_text(img, None)
    print("\nTEXT reading found:")
    for k, f in text["fields"].items():
        print(f"  {k:20s} {f['raw_text']!r}  {f['bbox'] if k.startswith('signature') else ''}")
    print("  not applicable:", sorted(text["not_applicable"]) or "-")

    merged = contracts.merge_readings(got, text["fields"])
    res = contracts.interpret(merged, text["not_applicable"])
    print("\nFINAL values:", {k: v for k, v in res["values"].items() if v})
    print("checks:", res["checks"])
    print("warnings:")
    for w in res["warnings"]:
        print("  -", w["message"])
    if not res["warnings"]:
        print("  none")


if __name__ == "__main__":
    main()
