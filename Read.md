# Class Chat Digest — Code Overview & Run Guide

**Class Chat Digest** is a local NLP project and web app built for college WhatsApp group chats written in **Egyptian Arabic, English, and Arabizi**. Upload a WhatsApp chat export (`.md`, `.txt`, or `.jsonl`) and it automatically extracts:

- **Deadlines & Exams** — sorted chronologically with relative Arabic/English dates resolved into real calendar dates (past deadlines separated from upcoming ones)
- **Announcements & Schedule Changes** — cancelled/postponed lectures, room updates, doctor notices, and forwarded academic announcements
- **Shared Files & Documents** — deduplicated list of PDFs, lab manuals, and sheets tagged with their detected course code (e.g., `PHY111`, `CHE142`, `MEC011`)
- **Important Links & Forms** — separates Google/Microsoft Forms and study links from WhatsApp invite links
- **Decisions & Requests** — group agreements and student questions, separated cleanly so questions about quizzes do not pollute confirmed deadlines

---

## Project Structure

| File | What It Does |
|---|---|
| `run_all.py` | Runs the full training and evaluation pipeline (`make_dataset` → `classify` → `evaluate`). |
| `run_website.bat` | One-click Windows launcher that starts the local website and opens `http://127.0.0.1:8000`. |
| `src/parse_chat.py` | Parses WhatsApp Markdown (`.md`), standard `.txt`, and `.jsonl` exports, handling multi-line replies, quoted messages, `[Document]` tags, `[Forwarded]` markers, URLs, deleted messages, system calls, and vCards. |
| `src/preprocess.py` | Cleans and normalizes chat messages: removes URLs, `@mentions`, emojis, and diacritics; converts Arabic-Indic digits (`٣` → `3`); unifies Arabic letters (`أ إ آ → ا`, `ى → ي`, `ة → ه`); translates common Arabizi words; collapses repeated characters; and standardizes Egyptian spelling variants. |
| `src/dates.py` | Rule-based temporal resolver that converts Arabic and English expressions (`بكره`, `بعد بكره`, `الخميس الجاي`, `3/12`, `5 ديسمبر`, `الساعة 5`, `tomorrow`, `in 3 days`) into real ISO-8601 dates and times relative to when the message was sent. |
| `src/data_seeds.py` | Hand-written seed messages used for training (`TRAINING_SEEDS`), independent testing (`HOLDOUT_MESSAGES`), and noisy Arabizi stress testing (`STRESS_MESSAGES`). |
| `src/make_dataset.py` | Combines the seeds with bilingual message templates and chat noise to generate `data/train.jsonl` (1,760 messages), `data/test.jsonl` (160 messages), and `data/stress.jsonl` (40 messages). |
| `src/classify.py` | Trains and compares **Bag of Words**, **TF-IDF**, and optional **Word2Vec (Skip-gram)** classifiers using `LogisticRegression`, computes bootstrap 95% confidence intervals, and saves the best model to `results/model.joblib`. |
| `src/digest.py` | Core college digest engine: extracts course codes, filters filler/noise, runs a hybrid classifier (ML probabilities + college rules to separate questions from deadlines and detect announcements), categorizes links, deduplicates messages, and formats Markdown/TXT/JSON output. |
| `src/evaluate.py` | Evaluates classification accuracy/F1, stress-test performance, and date/time resolution on `data/date_tests.jsonl`; writes `results/results.md` and `results/results.json`. |
| `src/app.py` | FastAPI backend serving the upload UI, health check (`GET /api/health`), and digest endpoint (`POST /api/digest`). |
| `src/static/index.html` | Self-contained, offline web UI with drag-and-drop upload, dark/light theme toggle, collapsible filters drawer, animated KPI cards, course filter pills, tabs, search, copy buttons, and `.md`/`.json` downloads. |
| `NLP_Project_Guide.pdf` | Detailed NLP guide mapping every NLP concept in the codebase to its exact file and line numbers. |

---

## How to Run

> **Python note:** On this machine, dependencies (`scikit-learn`, `joblib`, `numpy`, `fastapi`, `uvicorn`, `python-multipart`) are installed in **Python 3.12** (`C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe`). If you use another Python environment, install them first with `pip install -r requirements.txt fastapi uvicorn python-multipart`.

### 1. Run the Website (Recommended)

Double-click **`run_website.bat`** in the project folder. It automatically launches the FastAPI server and opens:

```text
http://127.0.0.1:8000
```

Or run it from PowerShell:

```powershell
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" src/app.py
```

Drag and drop any WhatsApp `.md`, `.txt`, or `.jsonl` export to generate the digest.

### 2. Run from the Command Line (CLI)

```powershell
# Summarize a WhatsApp Markdown export into a Markdown report
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" src/digest.py --chat "path/to/chat.md" --output results/my_digest.md

# Filter by the last 7 days
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" src/digest.py --chat "path/to/chat.md" --days 7 --output results/week.md

# Filter by course code (e.g., PHY111, CHE142, MAT111)
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" src/digest.py --chat "path/to/chat.md" --course PHY111 --output results/phy111.md

# Custom date range, JSON output, or include WhatsApp invite links
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" src/digest.py --chat "path/to/chat.md" --since 2026-11-01 --until 2026-11-30 --format json --output results/nov.json
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" src/digest.py --chat "path/to/chat.md" --limit 0 --include-wa-links --output results/full.md
```

### 3. Retrain & Evaluate Everything

```powershell
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" run_all.py
```

Outputs are written to `results/model.joblib`, `results/results.md`, and `results/results.json`.

---

## Verified Benchmark Results

| Benchmark | Result |
|---|---|
| BoW + LogisticRegression (test) | `0.906` accuracy / `0.907` macro-F1 |
| **TF-IDF + LogisticRegression (test)** | **`0.969` accuracy / `0.969` macro-F1** (95% CI: `0.938–0.994`) |
| Word2Vec avg + LogisticRegression (test) | `0.912` accuracy / `0.913` macro-F1 |
| Stress test (40 Arabizi/noisy msgs) | `0.775` accuracy (TF-IDF & Word2Vec) |
| Date & time resolution | `30/30` dates, `14/14` times |

For a full explanation of every NLP technique and its exact file and line range, open **`NLP_Project_Guide.pdf`**.
