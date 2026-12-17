# Tests

```
tests/
  conftest.py       shared fixtures (no pretrained OCR download, a throw-away PostgreSQL for the tests that need one)
  data/             sample pictures used by the tests
  unit/             pure functions: no database, no model, no browser. Fast (seconds).
  integration/      several parts together: PostgreSQL accounts / history, the API, the Streamlit pages (AppTest), the OCR training
```

Run them from the project folder (the one that contains `documind/`), in the environment where the project is installed:

```
pip install pytest                       # (+ httpx, nbformat for the integration tests)
python -m pytest -q tests/unit           # the unit tests only
python -m pytest -q tests/integration    # needs PostgreSQL: set DOCUMIND_TEST_DATABASE_URL, or `pip install pgserver`
python -m pytest -q tests                # everything
python -m pytest -q tests/unit/test_table_columns.py -k headerless    # one file, one test
```

| unit test file | what it protects |
|---|---|
| `test_table_columns.py` | line items read column by column: wrapped / centred descriptions, a header that cannot be read, columns named from the numbers, repairs by arithmetic |
| `test_small_text.py` | the small-text reader (RapidOCR, optional), fusing readings, dates written with spaces, a year with one wrong digit |
| `test_upscale.py` | small text is enlarged before the OCR, boxes come back in the original pixels |
| `test_calc_verify.py` | the calculation check (rows, totals, no false alarm when the tax is added under the rows) |
| `test_pdf_export.py` | the PDF report (one section per document, accents, Arabic, long tables, HTML escaped) |
| `test_postprocess.py`, `test_invoice_fields_checks.py`, `test_dates.py`, ... | the rules that turn OCR words into fields and checks |
| `test_ui_theme.py`, `test_ui_charts.py` | the HTML / CSS the Streamlit pages draw |

The optional dependency of a test is skipped, not failed, when it is missing (Tesseract, PyMuPDF, a font, PostgreSQL).


## n8n automation

The project includes an optional n8n service and an importable OCR webhook workflow. Start it with `docker compose up -d n8n` (and PostgreSQL with `docker compose up -d db`), then follow [`n8n/README.md`](n8n/README.md) to import the workflow. The workflow accepts a document upload, calls the existing DocuMind `/extract` endpoint, and returns the OCR result.
