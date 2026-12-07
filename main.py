"""
Class Chat Digest
=================
Reads a class group chat and prints three lists: the deadlines (with a real
date), the decisions, and the requests.

Run:  python main.py              (demo chat + all the scores)
      python main.py chat.txt     (digest of your own WhatsApp export)

The code below is the four steps of the project, in order:
  1. clean the text          clean()
  2. find the dates          find_when()
  3. classify each message   train_models()
  4. print the digest        make_digest()
"""

import datetime as dt
import json
import os
import re
import sys

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["deadline", "decision", "request", "chatter"]
SECTIONS = ["deadline", "decision", "request"]
TITLES = {"deadline": "DEADLINES", "decision": "DECISIONS", "request": "REQUESTS"}


def load(name):
    """Read one of the data files (one JSON object per line)."""
    with open(os.path.join(HERE, "data", name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ===========================================================================
# 1. Cleaning
# ===========================================================================
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u2B00-\u2BFF]")
DIACRITICS = re.compile("[\u064B-\u0652\u0670\u0640]")   # tashkeel and tatweel
REPEATED = re.compile(r"(.)\1{2,}")                        # 3+ same letters
PUNCT = re.compile(r"[^\w\s]")
SPACES = re.compile(r"\s+")

# Arabic-Indic digits -> normal digits, so "٣/١٢" and "3/12" look the same.
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Arabizi words: Arabic written with Latin letters and numbers (7 = ح, 3 = ع).
ARABIZI = {
    "2na": "انا", "ana": "انا", "enta": "انت", "enty": "انتي",
    "7aga": "حاجه", "3ayez": "عايز", "3ayza": "عايزه", "mesh": "مش", "msh": "مش",
    "ya3ni": "يعني", "kda": "كده", "keda": "كده", "ezay": "ازاي", "fe": "في",
    "fi": "في", "momken": "ممكن", "3la": "على", "3an": "عن", "mn": "من",
    "bokra": "بكره", "bukra": "بكره", "delwa2ty": "دلوقتي", "3ashan": "عشان",
    "khalas": "خلاص", "tayeb": "طيب", "ma3aya": "معايا", "sa7": "صح",
}


def normalize_letters(text):
    """Write the same Arabic letter the same way: أ إ آ -> ا, ى -> ي, ة -> ه."""
    for old, new in [("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")]:
        text = text.replace(old, new)
    return text


def clean(text):
    """Remove noise and normalize the text, so the classifier sees plain words."""
    text = text.lower()
    text = URL.sub(" ", text)                                   # links
    text = MENTION.sub(" ", text)                               # @mentions
    text = EMOJI.sub(" ", text)                                 # emojis
    text = text.translate(DIGITS)                               # ٣ -> 3
    text = DIACRITICS.sub("", text)                             # tashkeel
    text = normalize_letters(text)
    text = " ".join(ARABIZI.get(w, w) for w in text.split())    # 7aga -> حاجه
    text = REPEATED.sub(r"\1", text)                            # مششش -> مش
    text = PUNCT.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def words(text):
    """The cleaned text as a list of words (what word2vec needs)."""
    return clean(text).split()


# ===========================================================================
# 2. Dates: "بكره" / "الخميس الجاي" / "3/12 الساعة 5"  ->  a real datetime
# ===========================================================================
WEEKDAYS = {"السبت": 5, "الاحد": 6, "الاتنين": 0, "الاثنين": 0,
            "التلات": 1, "الثلاث": 1, "الاربع": 2, "الخميس": 3, "الجمعه": 4}
MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "مايو": 5, "يونيو": 6,
          "يوليو": 7, "اغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "نوفمبر": 11,
          "ديسمبر": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5,
          "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
NEXT_WORDS = ("الجاي", "الجاية", "الجايه", "القادم", "اللي جاي", "اللي جاية")
AM_WORDS = ("الصبح", "صباحا", "الفجر", "am")
PM_WORDS = ("بليل", "بالليل", "مساء", "العصر", "بعد الظهر", "pm")


def light_clean(text):
    """A light clean for dates: digits and Arabic letters, but keep the words."""
    text = text.lower().translate(DIGITS)
    text = DIACRITICS.sub("", text)
    return SPACES.sub(" ", normalize_letters(text)).strip()


def safe_date(year, month, day):
    """A real date, or None if it does not exist (31/2)."""
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def roll_forward(date, sent_at):
    """A written date already far in the past ("15 يناير" in December) = next year."""
    if date and date < sent_at.date() - dt.timedelta(days=30):
        return safe_date(date.year + 1, date.month, date.day) or date
    return date


def find_day(t, sent_at):
    """The date part of a message -> (date or None, the words that gave it)."""
    # 1) a written date: 3/12, 3-12-2026
    m = re.search(r"\b(\d{1,2})\s*[/\-.]\s*(\d{1,2})(?:\s*[/\-.]\s*(\d{2,4}))?\b", t)
    if m:
        year = int(m.group(3) or sent_at.year)
        date = safe_date(year + 2000 if year < 100 else year,
                         int(m.group(2)), int(m.group(1)))
        if date:
            return roll_forward(date, sent_at), m.group(0)
    # 2) 5 ديسمبر / 5 nov  and  ديسمبر 5
    months = "|".join(MONTHS)
    m = re.search(r"\b(\d{1,2})\s*(" + months + r")\b", t)
    if m:
        date = safe_date(sent_at.year, MONTHS[m.group(2)], int(m.group(1)))
        if date:
            return roll_forward(date, sent_at), m.group(0)
    m = re.search(r"\b(" + months + r")\s*(\d{1,2})\b", t)
    if m:
        date = safe_date(sent_at.year, MONTHS[m.group(1)], int(m.group(2)))
        if date:
            return roll_forward(date, sent_at), m.group(0)
    # 3) relative days ("بعد بكره" first, because it contains "بكره")
    for phrase, days in [("بعد بكره", 2), ("بكره", 1), ("النهارده", 0),
                         ("today", 0), ("امبارح", -1), ("yesterday", -1)]:
        if phrase in t:
            return sent_at.date() + dt.timedelta(days=days), phrase
    m = re.search(r"بعد\s+(\d+)\s*(يوم|ايام)", t)
    if m:
        return sent_at.date() + dt.timedelta(days=int(m.group(1))), m.group(0)
    if "بعد يومين" in t:
        return sent_at.date() + dt.timedelta(days=2), "بعد يومين"
    if "بعد اسبوع" in t or "الاسبوع الجاي" in t or "next week" in t:
        return sent_at.date() + dt.timedelta(days=7), "الاسبوع الجاي"
    # 4) a weekday name: "الخميس الجاي" = the next Thursday, always in the future
    for name, weekday in WEEKDAYS.items():
        if name in t:
            after = t[t.index(name) + len(name):][:12]
            days = (weekday - sent_at.weekday()) % 7
            if days == 0 and any(w in after for w in NEXT_WORDS):
                days = 7
            return sent_at.date() + dt.timedelta(days=days), name
    return None, None


def find_clock(t):
    """The time part of a message -> (hour, minute, the words that gave it)."""
    if "اخر اليوم" in t or "eod" in t:
        return 23, 59, "آخر اليوم"
    # "الساعة 5" / "الساعة 10 الصبح" / "5 بليل"
    m = re.search(r"الساعه\s*(\d{1,2})(?::(\d{2}))?\s*"
                  r"(الصبح|صباحا|الفجر|am|بليل|بالليل|مساء|العصر|بعد الظهر|pm)?", t)
    if m:
        hour, minute, marker = int(m.group(1)), int(m.group(2) or 0), m.group(3) or ""
    else:
        # "5:30pm" or "5 pm", written without "الساعة"
        m = re.search(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?", t)
        if m:
            hour, minute, marker = int(m.group(1)), int(m.group(2)), m.group(3) or ""
        else:
            m = re.search(r"\b(\d{1,2})\s*(am|pm)\b", t)
            if not m:
                return None
            hour, minute, marker = int(m.group(1)), 0, m.group(2)
    if marker in AM_WORDS and hour == 12:
        hour = 0
    elif marker in PM_WORDS and hour < 12:
        hour += 12
    elif not marker and 1 <= hour <= 8:
        hour += 12              # no am/pm: in a class chat 1-8 means the evening
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return hour, minute, m.group(0).strip()


def find_when(text, sent_at):
    """The main date function: a message + when it was sent -> (datetime, words).

    sent_at matters because "بكره" only means something next to the message time.
    """
    t = light_clean(text)
    # "بعد نص ساعة" / "بعد ساعة" are a delay from now, not a clock time
    if "بعد نص ساعه" in t:
        return sent_at + dt.timedelta(minutes=30), "بعد نص ساعة"
    if re.search(r"بعد\s+ساعه", t):
        return sent_at + dt.timedelta(minutes=60), "بعد ساعة"

    day, day_words = find_day(t, sent_at)
    clock = find_clock(t)
    if day and clock:
        return dt.datetime.combine(day, dt.time(clock[0], clock[1])), \
            f"{day_words} {clock[2]}"
    if day:
        return dt.datetime.combine(day, dt.time(0, 0)), day_words   # date, no time
    if clock:
        moment = dt.datetime.combine(sent_at.date(), dt.time(clock[0], clock[1]))
        if moment <= sent_at:
            moment += dt.timedelta(days=1)      # time only: today, or tomorrow if past
        return moment, clock[2]
    return None, None


def pretty(moment):
    """2026-11-26 17:00 -> 'Thu 26 Nov 2026, 17:00'."""
    text = moment.strftime("%a %d %b %Y")
    if moment.hour == 0 and moment.minute == 0:
        return text                             # no time was given
    return text + moment.strftime(", %H:%M")


# ===========================================================================
# 3. The three models
# ===========================================================================
class Word2VecModel:
    """Each message becomes the average of its word vectors, then LogisticRegression."""

    def fit(self, texts, labels):
        # epochs=30: read the messages 30 times, because the default 5 is too
        # few for 1,700 short messages and the vectors stay almost random.
        self.w2v = Word2Vec([words(t) for t in texts], vector_size=50,
                            min_count=1, epochs=30, seed=42, workers=1)
        self.clf = LogisticRegression(max_iter=1000)
        self.clf.fit(self.vectors(texts), labels)
        return self

    def vectors(self, texts):
        X = np.zeros((len(texts), self.w2v.vector_size))
        for i, text in enumerate(texts):
            vecs = [self.w2v.wv[w] for w in words(text) if w in self.w2v.wv]
            if vecs:
                X[i] = np.mean(vecs, axis=0)
        return X

    def predict(self, texts):
        return self.clf.predict(self.vectors(texts))


def train_models(train_rows):
    """Train the three models on the training messages.

    Same classifier (LogisticRegression) every time, so the only thing that
    changes is how the text is turned into numbers.
    """
    texts = [r["text"] for r in train_rows]
    labels = [r["label"] for r in train_rows]
    models = {
        "BoW": make_pipeline(CountVectorizer(), LogisticRegression(max_iter=1000)),
        "TF-IDF": make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000)),
        "word2vec": Word2VecModel(),
    }
    for model in models.values():
        model.fit(texts, labels)
    return models


def score(model, rows):
    """Accuracy of a model on a list of messages."""
    return accuracy_score([r["label"] for r in rows],
                          model.predict([r["text"] for r in rows]))


# ===========================================================================
# 4. The digest
# ===========================================================================
def make_digest(messages, model):
    """Sort the messages into the three sections, and date every deadline."""
    labels = model.predict([m["text"] for m in messages])
    sections = {name: [] for name in SECTIONS}
    for message, label in zip(messages, labels):
        if label not in sections:
            continue                                   # chatter: not in the digest
        item = dict(message)
        if label == "deadline":
            sent_at = dt.datetime.fromisoformat(message["ts"])
            item["due"], item["due_words"] = find_when(message["text"], sent_at)
        sections[label].append(item)
    sections["deadline"].sort(key=lambda m: m["due"] or dt.datetime.max)
    return sections


def print_digest(sections):
    """Print the three sections; every line keeps the message id and the sender."""
    for name in SECTIONS:
        print(f"\n{TITLES[name]} ({len(sections[name])})")
        for item in sections[name]:
            print(f"- [{item['id']}] {item['sender']}: {item['text']}")
            if name != "deadline":
                continue
            if item["due"]:
                print(f"    due: {pretty(item['due'])}   (from \"{item['due_words']}\")")
            else:
                print("    due: no date found - check the message")


def read_whatsapp(path):
    """Read a WhatsApp export (.txt) into the same message format as demo_chat.

    A line looks like:  [10/17/26, 5:04:17 PM] name: text
    A line that does not start with [date, time] is the next line of the
    previous message. System lines and <image omitted> are skipped.
    """
    line_start = re.compile(r"^\[(\d{1,2})/(\d{1,2})/(\d{2,4}), (\d{1,2}:\d{2}:\d{2}) ?([AP]M)\] (.*)$")
    messages = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip("\n\u200e\u200f")
            m = line_start.match(line)
            if not m:
                if messages and line.strip():
                    messages[-1]["text"] += " " + line.strip()   # next line of same message
                continue
            month, day, year, clock, ampm, rest = m.groups()
            if ": " not in rest:
                messages.append({"skip": True, "text": ""})      # system line, ignored below
                continue
            sender, text = rest.split(": ", 1)
            year = int(year) + 2000 if int(year) < 100 else int(year)
            when = dt.datetime.strptime(f"{month}/{day}/{year} {clock} {ampm}",
                                        "%m/%d/%Y %I:%M:%S %p")
            messages.append({"ts": when.isoformat(timespec="minutes"),
                             "sender": sender, "text": text})
    messages = [m for m in messages if not m.get("skip") and m["text"]
                and "omitted>" not in m["text"]]
    for i, m in enumerate(messages, start=1):
        m["id"] = f"wa-{i:04d}"
    return messages


# ===========================================================================
# Run everything
# ===========================================================================
def digest_whatsapp(path):
    """python main.py chat.txt -> train on our data, then make the digest of your chat."""
    models = train_models(load("train.jsonl"))
    messages = read_whatsapp(path)
    print(f"read {len(messages)} messages from {path}")
    print_digest(make_digest(messages, models["TF-IDF"]))


def main():
    if len(sys.argv) > 1:               # a WhatsApp file was given
        digest_whatsapp(sys.argv[1])
        return
    print("=== 1. Comparing the three models ===")
    models = train_models(load("train.jsonl"))
    test_rows, stress_rows = load("test.jsonl"), load("stress.jsonl")
    for name, model in models.items():
        print(f"{name:10s} test {score(model, test_rows):.3f}   "
              f"stress {score(model, stress_rows):.3f}")

    print("\n=== 2. Date rules (30 sentences with a known date) ===")
    rows = load("date_tests.jsonl")
    dates_right = times_right = times_total = 0
    for row in rows:
        moment, _ = find_when(row["text"], dt.datetime.fromisoformat(row["ts"]))
        if moment and str(moment.date()) == row["gold_date"]:
            dates_right += 1
        if row["gold_time"]:
            times_total += 1
            if moment and moment.strftime("%H:%M") == row["gold_time"]:
                times_right += 1
    print(f"dates {dates_right}/{len(rows)} correct, "
          f"times {times_right}/{times_total} correct")

    print("\n=== 3. Digest of the demo chat ===")
    demo = load("demo_chat.jsonl")
    sections = make_digest(demo, models["TF-IDF"])
    print_digest(sections)

    print("\n=== 4. Did it find the right messages? ===")
    for name in SECTIONS:
        found = {m["id"] for m in sections[name]}
        wanted = {m["id"] for m in demo if m["label"] == name}
        print(f"{name:9s} {len(found & wanted)}/{len(wanted)} found")
    right = sum(1 for m in sections["deadline"] if m["due"] and
                m["due"].isoformat(timespec="minutes") == m.get("gold_date"))
    print(f"dates     {right}/{len(sections['deadline'])} correct")


if __name__ == "__main__":
    main()
