# data/
* `raw/`       original datasets (e.g. `raw/FATURA/`). Read only: never edit these files.
* `interim/`   OCR cache created by `documind.data.prepare` (safe to delete).
* `processed/` `corpus.jsonl` (+ `corpus.meta.json`): OCR words with labels, input of the training step.
* `toy/`       fake dataset from `scripts/make_toy_data.py`, only to test the pipeline.
* `scans/`     the original pictures / PDFs of every reading, one folder per account (`scans/<user id>/<history id>.<ext>`). The history itself is in PostgreSQL.
* `documind.db` the OLD SQLite database (accounts + history). No longer used: copy it into PostgreSQL once with `python -m scripts.migrate_sqlite_to_postgres`.
