# Class Chat Digest

Reads a class group chat (Egyptian Arabic, English, Arabizi) and prints three
lists:

- **Deadlines** - what must be handed in, with the date turned into a real date
- **Decisions** - what the group agreed on
- **Requests** - what someone asked for

Every line keeps the message id and the sender, so you can jump back to the
original message and check it.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

It prints everything: the three models compared, the date rules scored, the
digest of the demo chat, and whether it found the right messages. It takes
about one second.

## The files

```
class_chat_digest/
├── main.py              # the whole project
├── requirements.txt
├── data/
│   ├── train.jsonl      # 1,760 training messages
│   ├── test.jsonl       # 160 hand-written test messages
│   ├── stress.jsonl     # 40 Arabizi / noisy messages
│   ├── demo_chat.jsonl  # a 3-day chat to try the digest on
│   └── date_tests.jsonl # 30 sentences with a known date
└── README.md
```

`main.py` has four parts, in the order the project works:

**1. Cleaning.** Remove links, @mentions and emojis, convert Arabic-Indic
digits (٣ -> 3), unify Arabic letters (أ إ آ -> ا, ة -> ه), collapse repeated
letters (مششش -> مش), and translate a small list of Arabizi words (7aga ->
حاجه). The cleaned text is what the classifier sees.

**2. Dates.** Rules, not a model: "بكره" = tomorrow, "بعد بكره" = the day
after, "الخميس الجاي" = the next Thursday, "3/12" = 3 December, "الساعة 5" =
17:00. Everything is counted from the time the message was sent. When there is
no date, the digest says "no date found" instead of guessing.

**3. The three models.** Each message gets one label: `deadline`, `decision`,
`request` or `chatter`. Three ways of turning text into numbers, all with the
same classifier (LogisticRegression) so the comparison is fair:

- **BoW**: count the words.
- **TF-IDF**: count the words, but give rare words more weight.
- **word2vec**: train word vectors on the training messages, then average the
  vectors of the words in each message.

**4. The digest.** Classify every message, keep the three sections, sort the
deadlines by date, and print each item with its message id.

## Results (from an actual run of `python main.py`)

Message classification, 160 hand-written test messages the models never saw:

| model | test | stress (Arabizi) |
|---|---|---|
| BoW | 0.944 | 0.625 |
| TF-IDF | 0.975 | 0.750 |
| word2vec | 0.919 | 0.750 |

- Dates: 30/30 correct dates, 14/14 correct times.
- Digest of the demo chat: 9/9 deadlines, 5/5 decisions, 7/7 requests, and
  9/9 due dates correct.

The drop from 0.97 to 0.75 is the most honest number here: the test set was
written by the same person who wrote the training messages, so it looks like
the training data. The stress test is written the way people really type.

## Limits

- The data is synthetic. No real chat is stored or published.
- 160 test messages is small, so the accuracy could move a few points.
- Date rules cover the common expressions, not every way of saying a date
  ("آخر الشهر" and "بعد المحاضرة" are not resolved).
- The classifier looks at one message at a time, not at the messages before it.

## Using your own WhatsApp chat

In WhatsApp: open the chat -> Export chat -> Without media. Put the .txt file
next to `main.py` and run:

```bash
python main.py chat.txt
```

`read_whatsapp()` in `main.py` turns each line `[10/17/26, 5:04:17 PM] name: text`
into a message (id, time, sender, text), then the normal digest runs on it.
Do not upload your chat to GitHub: it has real names and phone numbers.

Note: the model is trained on our synthetic messages, so on a real chat it
marks many ordinary messages as deadlines, decisions or requests. Say this in
the presentation: it is the same gap as the stress test, and real labelled
data is the next step.

## What to say in the presentation (5 minutes)

1. The problem: important messages get lost in hundreds of chat messages.
2. Show the digest: 3 sections, each linked to the original message.
3. Show the 4 steps: clean -> classify -> extract dates -> digest.
4. Show the table: TF-IDF beat BoW and word2vec on clean text.
5. Show the stress test: on real Arabizi, accuracy drops to 75%. That is why
   the next step would be more real (anonymized) data and a pretrained Arabic
   model such as MARBERT.
