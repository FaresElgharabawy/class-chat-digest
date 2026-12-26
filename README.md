# Class Chat Digest

Turns a college WhatsApp group chat (Egyptian Arabic, English, Arabizi) into a short,
dated digest. Every line keeps the message id and the sender, so any claim can be checked
against the original message.

**Course:** AIE241 Natural Language Processing · **Discussion slot:** Monday 14:50 · December 2026

| Name | ID | Program |
|---|---|---|
| Fares Hisham Ahmed | 224121681 | AIE |
| Ahmed Mohamed Abdelrahman | 224118319 | AIE |
| Abdelrhman Mohamed Abd elkhalek | 224123369 | AIS |
| Ahmed Hany Elgendy | 224111844 | AIE |

## What the system produces

Input: one WhatsApp export (`.md`, `.txt` or the project's `.jsonl`). Output: markdown, text or JSON.

- **Deadlines & Exams** — sorted by the resolved calendar date, past deadlines separated from upcoming ones
- **Announcements & Schedule Changes** — cancellations, postponements, room changes, doctor notices
- **Decisions** — what the group agreed on
- **Requests & Questions** — filtered so "is there a quiz tomorrow?" is not counted as a deadline
- **Shared Files & Documents** — PDFs and sheets, tagged with a detected course code (PHY111, CHE142, ...)
- **Important Links & Forms** — Google/Microsoft Forms and study links separated from WhatsApp invite links

## Where everything is

```
class_chat_digest/
├── run_all.py                 # MAIN SCRIPT: builds the data, trains the models, evaluates everything
├── requirements.txt
├── data/
│   ├── train.jsonl            # 1,760 generated training messages
│   ├── test.jsonl             # 160 hand-written test messages
│   ├── stress.jsonl           # 40 Arabizi / noisy messages
│   └── date_tests.jsonl       # 30 sentences with a known date
├── src/
│   ├── preprocess.py          # cleaning + Arabic normalization
│   ├── parse_chat.py          # WhatsApp .md / .txt / .jsonl parser
│   ├── dates.py               # "بكره" / "الخميس الجاي" -> 2026-11-26
│   ├── data_seeds.py          # hand-written seed messages
│   ├── make_dataset.py        # seeds + templates -> train / test / stress
│   ├── classify.py            # BoW vs TF-IDF vs word2vec, same LogisticRegression
│   ├── digest.py              # the digest engine (sections, filters, output)
│   ├── evaluate.py            # scores classification, stress set, dates
│   ├── app.py                 # local web app (FastAPI)
│   └── static/index.html      # the upload page
└── results/                   # written by run_all.py
    ├── results.md             # the benchmark numbers
    ├── results.json
    └── model.joblib           # the trained model
```

## Requirements

- Python 3.10 or newer
- CPU only, no GPU, no API keys, no internet at run time
- Packages, exactly as listed in `requirements.txt`:

| package | used for |
|---|---|
| scikit-learn | the three classifiers, TF-IDF, metrics, train/test split |
| gensim | the word2vec model |
| numpy | vectors, bootstrap intervals |
| joblib | saving and loading the trained model |
| fastapi, uvicorn, python-multipart | the local web app |

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Model and configuration settings

Every setting is in the source file named beside it; nothing is hidden in a config file.

| stage | setting | value |
|---|---|---|
| cleaning (`preprocess.py`) | links, mentions, emojis, diacritics, punctuation | removed |
| | Arabic-Indic digits | `٣` -> `3` |
| | letter unification | `أ إ آ` -> `ا`, `ى` -> `ي`, `ة` -> `ه` |
| | repeated letters | collapsed (`مششش` -> `مش`) |
| | Arabizi dictionary | about 60 words (`7aga` -> `حاجه`) |
| BoW model (`classify.py`) | `CountVectorizer` | `ngram_range=(1,2)`, `min_df=2` |
| TF-IDF model (`classify.py`) | `TfidfVectorizer` | `ngram_range=(1,2)`, `min_df=2`, `sublinear_tf=True` |
| word2vec model (`classify.py`) | gensim `Word2Vec` | `vector_size=100`, `window=5`, `min_count=1`, `epochs=30`, `seed=42`, `workers=1`; a message vector is the mean of its word vectors |
| all three | `LogisticRegression` | `max_iter=1000`, `class_weight="balanced"`, default L2 |
| split | `train_test_split` | 1,760 train / 160 test, stratified, `random_state=42` |
| intervals | bootstrap | 1,000 resamples, `seed=42` |
| digest rule layer (`digest.py`) | deadline | needs the model label plus a deadline word and an academic topic, model confidence >= 0.78 |
| | decision | needs the model label, a decision verb, >= 4 words, confidence >= 0.78 |
| | request | needs >= 0.60 and >= 3 words; a question mark overrides to Requests |
| | announcement | cancellation or announcement pattern overrides to Announcements |
| saved model | `results/model.joblib` | TF-IDF + LogisticRegression (the best of the three) |

## Dataset

The dataset ships with the repository, so nothing needs to be downloaded. It is generated
and hand-written, not scraped:

| file | rows | what it is |
|---|---|---|
| `data/train.jsonl` | 1,760 | 391 hand-written seeds plus bilingual templates and chat noise, 440 per label |
| `data/test.jsonl` | 160 | hand-written messages the models never see, 40 per label |
| `data/stress.jsonl` | 40 | Arabizi, typos and English mixes: the honest set |
| `data/date_tests.jsonl` | 30 | sentences with a known date and time |

To rebuild the generated files from the seeds:

```bash
python src/make_dataset.py     # rewrites data/train.jsonl, test.jsonl, stress.jsonl
```

**No real chat is included in this repository.** Development was tested on a real college
group chat privately, and it is not in the repo, not in its history and not in any result
file. Every message in `data/` and in `results/` comes from the seeds, the templates or the
hand-written test sets.

To run the digest on your own chat, export the group from WhatsApp (chat menu -> More ->
Export chat, without media) and pass the file:

```bash
python src/digest.py --chat "path/to/WhatsApp Chat.txt" --output results/my_digest.md
```

## Run it: one example, step by step

**1. Install** (once): `pip install -r requirements.txt`

**2. Train and evaluate everything** (about ten seconds on a laptop CPU):

```bash
python run_all.py
```

It runs `make_dataset.py`, `classify.py`, `evaluate.py` in that order and writes
`results/results.md`, `results/results.json` and `results/model.joblib`. The last lines are

```
trained BoW + LogisticRegression in 0.02s
trained TF-IDF + LogisticRegression in 0.03s
trained word2vec average + LogisticRegression in 0.41s
Done: test=0.969, dates=30/30, times=14/14

Done. Open results/results.md for the numbers.
```

**3. Run the digest on a small chat.** This repository ships no chat export, so the example
writes four messages to a file first. Each line is one message with an id, a timestamp, a
sender and the text:

```bash
cat > /tmp/my_chat.jsonl <<'EOF'
{"id":"m1","ts":"2026-11-25T09:00","sender":"سارة","text":"الاسايمنت التاني لازم يتسلم بكره"}
{"id":"m2","ts":"2026-11-25T09:05","sender":"أحمد","text":"تمام هنقسمه على 3 مجموعات"}
{"id":"m3","ts":"2026-11-25T09:10","sender":"نور","text":"مين يقدر يراجع الكود بتاعي؟"}
{"id":"m4","ts":"2026-11-25T09:20","sender":"كريم","text":"الكويز يوم 3/12 الساعة 9 الصبح"}
EOF
python src/digest.py --chat /tmp/my_chat.jsonl
```

Expected output, exactly:

```
Class Chat Digest  2026-11-25 -> 2026-11-25  (4 messages)
=========================================================

DEADLINES (2)
- [m1] سارة: الاسايمنت التاني لازم يتسلم بكره
    due: Thu 26 Nov 2026   (from "بكره")
- [m4] كريم: الكويز يوم 3/12 الساعة 9 الصبح
    due: Thu 03 Dec 2026, 09:00   (from "3/12 الساعه 9 الصبح")

DECISIONS (1)
- [m2] أحمد: تمام هنقسمه على 3 مجموعات

REQUESTS (1)
- [m3] نور: مين يقدر يراجع الكود بتاعي؟
```

The relative date "بكره" becomes 26 November because the message was sent on the 25th, and
"3/12 الساعة 9 الصبح" becomes 3 December at 09:00. The three sections keep the message id
and the sender so each line can be traced back.

**4. Optional web app:** `python src/app.py`, then open <http://127.0.0.1:8000> and drop an
export in. On Windows, `Run App.bat` starts the same app in a desktop window.

Useful digest filters for a big group:

```bash
python src/digest.py --chat "path/to/chat.txt" --days 7            # last 7 days only
python src/digest.py --chat "path/to/chat.txt" --course PHY111     # one course code
python src/digest.py --chat "path/to/chat.txt" --since 2026-11-01 --until 2026-11-30 --format json
```

## Results

Test set, 160 hand-written messages the models never saw (`results/results.md`):

| model | accuracy | 95% CI | macro F1 | stress set accuracy |
|---|---|---|---|---|
| BoW + LogisticRegression | 0.906 | 0.856-0.950 | 0.907 | 0.600 |
| TF-IDF + LogisticRegression | **0.969** | 0.938-0.994 | **0.969** | 0.775 |
| word2vec average + LogisticRegression | 0.912 | 0.869-0.956 | 0.913 | 0.775 |

- Dates: 30/30 correct dates, 14/14 correct times.
- On a hand-labelled 34-message chat (not shipped with the repository) the digest reports 7 of 9 deadlines, 4 of 5 decisions
  and 7 of 7 requests, every reported item correct (precision 1.00), and all 7 due dates right.
  The two deadlines and one decision it misses are the ones the 0.78 gates reject.
- The drop from 0.969 to 0.775 is the most honest number in the project: the test set was
  written by the same people who wrote the training seeds, so it looks more like the training
  data than a real chat does.

## Where it fails

The main weakness is negation. The classifier sees a bag of words, so a negated sentence and
its positive twin have almost the same features:

| message | what it means | label it gets |
|---|---|---|
| الاسايمنت مش لازم يتسلم بكره | the assignment does not have to be submitted tomorrow | deadline |
| الاسايمنت لازم يتسلم بكره | the assignment must be submitted tomorrow | deadline |

The cause is the training data: the templates never produce a negated deadline, so the model
never learns that "مش" reverses the sentence. On a hand-built probe of 18 sentences the model
gets 0.556 right, and removing the negation words before training makes it worse (0.500),
which shows it is not reading negation at all.

Other limits: 160 test messages is small (the 95% intervals are in `results/results.md`); the
date rules cover common expressions only ("آخر الشهر" and "بعد المحاضرة" are left unresolved
rather than guessed); the classifier reads one message at a time, with no conversation context.

## AI assistance

Declared here and in the report, as the project guide asks. Every source file starts with a
`#Made By <name>` line naming who wrote it:

| file | author |
|---|---|
| `src/preprocess.py`, `src/parse_chat.py` | Ahmed Mohamed Abdelrahman |
| `src/classify.py`, `src/dates.py` | Fares Hisham Ahmed |
| `src/digest.py` | Abdelrhman Mohamed Abd elkhalek & Ahmed Hany Elgendy |
| `src/data_seeds.py`, `src/make_dataset.py`, `src/evaluate.py`, `src/app.py` | AI (`#Made By Ai`) |

The AI-written parts were reviewed, run and edited by the team, and every number above comes
from `results/` and can be reproduced with `python run_all.py`.
