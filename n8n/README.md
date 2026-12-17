# n8n x DocuMind

n8n automates what happens **around** the FastAPI server: it sends documents to `POST /extract`, writes the CSV, and warns you when a document needs a look. DocuMind itself is unchanged.

```
inbox folder ──┐
               ├─> n8n ──> POST /extract ──> CSV file  +  e-mail if "needs review"
webhook (curl) ┘
every weekday 9:00 ──> GET /review?status=pending ──> e-mail digest
```

| Workflow file | What it does |
|---|---|
| `workflows/01_folder_inbox.json` | A file dropped in `n8n/files/inbox/` is read by DocuMind. One CSV per document goes to `n8n/files/out/<type>/`. An e-mail is sent when a check failed or the average confidence is under 0.85 (the same rule as the Review queue). |
| `workflows/02_webhook_extract.json` | `POST http://localhost:5678/webhook/documind` with a `file` field. Returns JSON: `doc_type`, `avg_confidence`, `needs_review`, `reasons`, `row`, `csv`. This is the entry point for any other tool (a form, a script, another n8n flow). |
| `workflows/03_review_digest.json` | Every weekday at 9:00, lists the documents waiting in the Review queue and e-mails the list (nothing is sent when the queue is empty). |

## Setup (about 10 minutes)

1. **Start the API so that Docker can reach it.** The models, Tesseract and the GPU are on your computer, so the API stays outside Docker:
   `uvicorn documind.api.main:app --host 0.0.0.0 --port 8000`
   (`--host 0.0.0.0` instead of 127.0.0.1: n8n calls it as `http://host.docker.internal:8000`.)
2. **Start n8n:** `docker compose up -d`, then open http://localhost:5678 and create the owner account.
   On Linux, if n8n cannot write in `n8n/files`: `chmod -R 777 n8n/files`.
3. **Get the API token:** `python n8n/get_token.py`. It prints the header to paste in step 4. With a token, every document n8n reads is saved in that account's history and goes to the Review queue; without it the reading works but nothing is saved.
4. **Create the credentials** in n8n (Credentials > Create):
   - **Header Auth**, named `DocuMind API token`: Name `Authorization`, Value `Bearer <token>`.
   - **SMTP**, named `DocuMind SMTP` (Gmail: smtp.gmail.com, port 465, SSL, an app password).
5. **Import the 3 workflows** (Workflows > Import from file). Open each one: select the two credentials in the HTTP and Email nodes, and replace `you@example.com` / `documind@localhost` in the Email nodes. Then **Publish** (activate) them.

## Test

```
curl.exe -F "file=@tests/data/british_cheque.png" http://localhost:5678/webhook/documind
```

(Use the *Test URL* `/webhook-test/documind` and "Listen for test event" while the workflow is not published.) For the folder flow, copy any scan into `n8n/files/inbox/` and look in `n8n/files/out/`.

## Good to know

- **Slow first reading:** the first call loads the YOLO / TrOCR models. The HTTP node waits up to 5 minutes.
- **Local File Trigger:** n8n disables it by default; `docker-compose.yml` turns it back on (`NODES_EXCLUDE`) and limits file access to `n8n/files` (`N8N_RESTRICT_FILE_ACCESS_TO`). Polling is on because file events do not cross Docker Desktop bind mounts.
- **Port 5678 is bound to 127.0.0.1.** The webhook has no password of its own; if you expose it, add Header Auth on the Webhook node.
- **Another channel than e-mail:** replace the two *Email* nodes by Slack / Telegram / Teams nodes; the data they receive (`file`, `doc_type`, `avg_confidence`, `reasons`) does not change.
- **API address:** `http://host.docker.internal:8000` is written in the HTTP nodes. If the API runs elsewhere, change it there.
- n8n is pinned to `3.4.1`. Do not switch to `latest` without reading the n8n release notes.
