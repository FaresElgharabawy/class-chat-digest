#Made By Ai
import datetime as dt
import json
import os
import random

from data_seeds import HOLDOUT_MESSAGES, STRESS_MESSAGES, TRAINING_SEEDS

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SRC_DIR, "..", "data")

ARABIC_COURSES = [
    "NLP", "الشبكات", "قواعد البيانات", "هندسة البرمجيات", "الذكاء الاصطناعي",
    "الجرافيكس", "المترجمات", "الإحصاء", "هيكل البيانات", "تعلم الآلة",
    "نظم التشغيل", "الرياضة 3",
]
ARABIC_ITEMS = [
    "الاسايمنت", "الاسايمنت التاني", "المشروع", "الريبورت", "الكويز", "اللاب",
    "الشيت", "البروجكت", "التكليف", "الواجب", "البرزنتيشن", "الميدتيرم", "الفاينل",
]
ARABIC_DUE_PHRASES = [
    "بكرة", "بعد بكرة", "النهاردة بليل", "الخميس الجاي", "الأسبوع الجاي",
    "آخر الأسبوع", "يوم 3/12", "5 ديسمبر", "بعد يومين", "السبت الساعة 10",
    "الجمعة الجاية الساعة 8 بليل", "آخر اليوم", "يوم الاتنين", "بعد 3 أيام",
]
ARABIC_PLACES = ["المكتبة", "الكافتيريا", "قاعة 3", "اللابتوب لاب", "جروب التليجرام", "الموقع", "الكلاس"]
ARABIC_NAMES = ["أحمد", "محمد", "سارة", "مريم", "يوسف", "علي", "نور", "حسن", "دينا", "كريم"]
ARABIC_TOPICS = [
    "الـ tokenization", "الـ embeddings", "الـ TF-IDF", "الـ preprocessing",
    "الـ attention", "الـ classification", "الـ clustering", "الـ summarization",
]
ARABIC_THINGS = ["الشيت", "الكتاب", "الفلاشة", "الشاحن", "السلايدات", "اللينك", "الملف"]
COUNT_NUMBERS = ["2", "3", "4", "5"]
MEETING_TIMES = ["السبت", "بكرة", "الأسبوع الجاي", "الساعة 8", "الخميس", "بعد المحاضرة"]
FOOD_OPTIONS = ["كشري", "بيتزا", "شاورما", "فول", "طعمية", "مكرونة", "ساندوتشات"]
GAME_OPTIONS = ["ماتش", "بلايستيشن", "كوتشينة"]

ENGLISH_COURSES = ["NLP", "Databases", "Networks", "Software Engineering", "AI", "Compilers", "Statistics"]
ENGLISH_ITEMS = ["assignment", "project", "report", "quiz", "lab", "sheet", "presentation"]
ENGLISH_DUE_PHRASES = ["tomorrow", "on 3/12", "next Thursday", "on Friday", "this weekend", "in 3 days", "today at 11 pm"]
ENGLISH_MEETING_TIMES = ["on Saturday", "tomorrow", "next week", "at 8 pm", "on Thursday"]
ENGLISH_PLACES = ["the library", "the cafeteria", "room 3", "the lab"]
ENGLISH_TOPICS = ["BERT", "TF-IDF", "word2vec", "a small seq2seq model", "the Egyptian dataset"]
ENGLISH_THINGS = ["book", "slides", "charger", "flash drive", "link", "file"]

TEMPLATE_SLOTS = {
    "course": ARABIC_COURSES, "item": ARABIC_ITEMS, "due": ARABIC_DUE_PHRASES, "place": ARABIC_PLACES,
    "name": ARABIC_NAMES, "name2": ARABIC_NAMES, "topic": ARABIC_TOPICS, "thing": ARABIC_THINGS,
    "n": COUNT_NUMBERS, "when": MEETING_TIMES, "food": FOOD_OPTIONS, "game": GAME_OPTIONS,
    "course_en": ENGLISH_COURSES, "item_en": ENGLISH_ITEMS, "due_en": ENGLISH_DUE_PHRASES,
    "when_en": ENGLISH_MEETING_TIMES, "place_en": ENGLISH_PLACES, "topic_en": ENGLISH_TOPICS,
    "thing_en": ENGLISH_THINGS,
}

MESSAGE_TEMPLATES = {
    "deadline": [
        "يا جماعة {item} {course} لازم يتسلم {due}",
        "{item} {course} آخره {due} متنسوش",
        "فاضل {n} أيام على {item} بتاع {course}",
        "لازم نخلص {item} {course} قبل {due}",
        "ميعاد تسليم {item} {course} {due}",
        "{item} {course} deadline {due}",
        "متنسوش ترفعوا {item} {course} {due}",
        "الدكتور قال {item} {course} يتسلم {due}",
        "{item} {course} بيتقفل {due}",
        "{course_en} {item_en} is due {due_en}",
        "the {item_en} for {course_en} is due {due_en}, don't forget",
        "the {item_en} deadline is {due_en}",
    ],
    "decision": [
        "خلاص اتفقنا هنذاكر {course} {when} في {place}",
        "القرار النهائي إن {item} {course} هيتقسم على {n} مجموعات",
        "هنعمل {item} {course} مع بعض {when}",
        "اتفقنا مع الدكتور نأجل {item} لـ {due}",
        "قررنا نستخدم {topic} في المشروع",
        "ماشي هنقابل بعض {when} في {place}",
        "اتفقنا إن {name} هو اللي يعرض",
        "هنقسم الشغل: {name} يكتب و{name2} يراجع",
        "خلاص اخترنا موضوع {topic} للمشروع",
        "ok we agreed to meet {when_en} at {place_en}",
        "we decided to use {topic_en} for the project",
        "final plan: {name} writes the report and {name2} reviews it",
    ],
    "request": [
        "حد عنده {item} {course} يبعتهولي؟",
        "ممكن حد يشرحلي {topic}؟",
        "يا {name} ابعتلنا {item} {course}",
        "مين يقدر يجيب {thing} {when}؟",
        "لو حد عنده {thing} يرفعه على الجروب",
        "محتاج مساعدة في {topic}، حد فاضي؟",
        "ينفع حد يبعتلي لينك {item}؟",
        "مين عنده {thing}؟",
        "محتاج حد يراجع {item} بتاعي",
        "can someone send me the {item_en} for {course_en}?",
        "does anyone have the {thing_en}?",
        "please send the {item_en} link",
    ],
    "chatter": [
        "صباح الخير يا {name}",
        "الجو حر النهاردة يا جماعة",
        "أنا زهقان من {course}",
        "المحاضرة كانت طويلة أوي",
        "أنا جعان وعايز آكل {food}",
        "ههههه {name} بجد",
        "أنا نمت في محاضرة {course}",
        "النت وقع عندي",
        "يلا بينا نتمشى",
        "مبروك يا {name}",
        "أنا تعبان النهاردة",
        "الكافتيريا زحمة",
        "مش عارف أذاكر {course}",
        "يلا نلعب {game}",
        "good morning guys",
        "lol same",
        "the weather is crazy today",
        "I am so tired today",
        "the {course_en} lecture was too long",
    ],
}


def fill_template(template, random_generator):
    slot_values = {slot_name: random_generator.choice(options) for slot_name, options in TEMPLATE_SLOTS.items()}
    return template.format(**slot_values)


def add_chat_noise(text, random_generator):
    if random_generator.random() < 0.30:
        text += " " + random_generator.choice(["😂", "🙏", "😅", "🔥", "👍", "❤️"])
    if random_generator.random() < 0.10:
        text = "يا جماعة " + text
    if random_generator.random() < 0.10:
        text = text.replace("ة", "ه")
    if random_generator.random() < 0.05:
        text = text + "!!"
    return text


def generate_messages_for_label(label, target_count, random_generator):
    generated_texts = []
    seen_texts = set()
    templates = MESSAGE_TEMPLATES[label]
    attempt_count = 0
    while len(generated_texts) < target_count and attempt_count < target_count * 40:
        attempt_count += 1
        candidate_text = add_chat_noise(fill_template(random_generator.choice(templates), random_generator), random_generator)
        if candidate_text not in seen_texts:
            seen_texts.add(candidate_text)
            generated_texts.append(candidate_text)
    return generated_texts


def attach_metadata(rows, id_prefix, start_timestamp, random_generator):
    for row_index, row in enumerate(rows, start=1):
        row["id"] = f"{id_prefix}-{row_index:04d}"
        offset_minutes = random_generator.randint(0, 27 * 24 * 60)
        row["ts"] = (start_timestamp + dt.timedelta(minutes=offset_minutes)).isoformat(timespec="minutes")
    return rows


def write_jsonl(file_path, rows):
    with open(file_path, "w", encoding="utf-8") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_datasets():
    random_generator = random.Random(42)
    os.makedirs(DATA_DIR, exist_ok=True)
    class_labels = ["deadline", "decision", "request", "chatter"]
    training_rows = []
    test_rows = []

    for label in class_labels:
        combined_training_texts = list(TRAINING_SEEDS[label]) + generate_messages_for_label(label, 400, random_generator)
        for text in combined_training_texts:
            training_rows.append({"text": text, "label": label})
        for text in HOLDOUT_MESSAGES[label]:
            test_rows.append({"text": text, "label": label})

    random_generator.shuffle(training_rows)
    random_generator.shuffle(test_rows)
    start_timestamp = dt.datetime(2026, 11, 1, 9, 0)
    attach_metadata(training_rows, "trn", start_timestamp, random_generator)
    attach_metadata(test_rows, "tst", start_timestamp, random_generator)

    stress_rows = [
        {"text": text, "label": label}
        for label, texts in STRESS_MESSAGES.items()
        for text in texts
    ]
    random_generator.shuffle(stress_rows)
    attach_metadata(stress_rows, "str", start_timestamp, random_generator)

    write_jsonl(os.path.join(DATA_DIR, "train.jsonl"), training_rows)
    write_jsonl(os.path.join(DATA_DIR, "test.jsonl"), test_rows)
    write_jsonl(os.path.join(DATA_DIR, "stress.jsonl"), stress_rows)

    print(f"train: {len(training_rows)} messages")
    for label in class_labels:
        print(f"  {label:9s}", sum(1 for row in training_rows if row["label"] == label))
    print(f"stress: {len(stress_rows)} messages (Arabizi / noisy)")
    print(f"test : {len(test_rows)} messages (hand-written)")
    for label in class_labels:
        print(f"  {label:9s}", sum(1 for row in test_rows if row["label"] == label))


if __name__ == "__main__":
    build_datasets()
