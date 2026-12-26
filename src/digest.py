#Made By Abdelrahman Mohamed & Ahmed Hany
import argparse
import collections
import datetime as dt
import json
import os
import re
from urllib.parse import urlparse

import joblib

from dates import resolve_datetime
from parse_chat import load_chat_with_metadata
from preprocess import clean_text, normalize_arabic_letters, normalize_digits

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SRC_DIR, "..", "results")
DATA_DIR = os.path.join(SRC_DIR, "..", "data")
BASIC_SECTIONS = ["deadline", "decision", "request"]
BASIC_SECTION_TITLES = {"deadline": "DEADLINES", "decision": "DECISIONS", "request": "REQUESTS"}

COURSE_PREFIXES = (
    "PHY|PHYS|MAT|MATH|CHE|CHEM|MEC|MECH|CSE|CS|CSC|AIE|AI|ECE|EEE|EE|CE|CIV|"
    "GEO|ENG|HUM|LIB|LLB|BIO|ARC|ARCH|IND|MIS|MGT|FIN|ECON|STAT|BUS|LAW|MED|"
    "PHAR|DS|IT|IS|SE|SW|NET|SEC|NLP|ML|CV|EG|FG|GEN|BAS|ESC|LAN|PSC|ARB|HIS"
)
COURSE_CODE_PATTERN = re.compile(rf"(?<![A-Za-z0-9])({COURSE_PREFIXES})\s*[-_]?\s*(\d{{3}})(?![A-Za-z0-9])", re.IGNORECASE)
COURSE_PREFIX_ALIASES = {"MATH": "MAT", "CHEM": "CHE", "PHYS": "PHY", "MECH": "MEC", "ARCH": "ARC"}
ARABIC_COURSE_PATTERNS = [
    (re.compile(r"\b(?:فيزياء|فيزيا|فيزكس|physics)\b", re.IGNORECASE), "PHY"),
    (re.compile(r"\b(?:كيمياء|كيميا|chemistry)\b", re.IGNORECASE), "CHE"),
    (re.compile(r"\b(?:ماث|رياضه|رياضيات|calculus|math)\b", re.IGNORECASE), "MAT"),
    (re.compile(r"\b(?:ميكانيكا|ميكانيكس|رسم هندسي|drawing)\b", re.IGNORECASE), "MEC"),
]
URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@[\w.]+")

FILLER_MESSAGES = {
    "تمام", "اه", "ايوة", "ايوه", "لا", "ماشي", "اوك", "اوكي", "ok", "okay", "شكرا",
    "تسلم", "امين", "يارب", "صح", "غلط", "فاهم", "مفهوم", "حاضر", "طيب", "خلاص",
    "حلو", "جميل", "كويس", "هههه", "هه", "lol", "haha", "ty", "thx", "thanks",
    "yes", "no", "done", "same", "true", "nice", "good", "hi", "hello", "hey",
    "السلام عليكم", "وعليكم السلام", "صباح الخير", "مساء الخير", "يا جماعه",
}

QUESTION_PATTERN = re.compile(
    r"(?:[؟?]|^(?:هو|هوا|هي|هل|فيه|في\s+(?:كويز|اسايمنت|امتحان|شيت|واجب|محاضره|سكشن|لاب)|"
    r"مين\s|حد\s+(?:عنده|يعرف|رسم|حل|معاه|يقدر|فاهم)|ازاي|فين|امتي|امتى|امتا|ليه|كام\s)|"
    r"\b(?:امتي|امتى|امتا|ايه|اي)\s*$|ولا\s+(?:لا|ايه|اي|عادي|التيتوريال|التوتوريال|التوتوريل|كنفس|كانفس|canvas)\b|"
    r"صح\s*$|\bملغي[هة]?\s+(?:ولا|اصل))",
    re.IGNORECASE,
)

DEADLINE_PATTERN = re.compile(
    r"(?:deadline|due\s+(?:date|on|by|tomorrow)|submit\s+(?:by|before|on)|"
    r"لازم\s+(?:يتسلم|نسلم|نرفع|تتسلم|تترفع|يخلص|نخلص)|هيتسلم\s+(?:يوم|بكره|بعد|علي|على|في)|"
    r"اخر\s+(?:موعد|ميعاد|يوم|وقت)|اخره\s+|اخرها\s+|"
    r"(?:ميعاد|موعد)\s+(?:تسليم|التسليم|الكويز|الامتحان|الميدتيرم|المشروع|اللاب)|"
    r"التسليم\s+(?:يوم|بكره|بعد|قبل|الساعه|اونلاين|في|علي|على)|"
    r"تسليم\s+(?:الشيت|الاسايمنت|الريبورت|اللاب|البروجكت|المشروع|الواجب)|"
    r"(?:الكويز|الامتحان)\s+(?:يوم|بكره|بعد|النهارده|الساعه|الاسبوع)|ميدتيرم\s+(?:يوم|بكره|الاسبوع)|"
    r"عندنا\s+(?:كويز|امتحان|ميدتيرم|تسليم|برزنتيشن|اسايمنت)|فاضل\s+\d+\s*(?:يوم|ايام)|"
    r"بيتقفل\s+(?:يوم|الساعه|بكره)|متنسوش\s+(?:تسلم|ترفع|الكويز|الاسايمنت|الشيت|الريبورت|الامتحان))",
    re.IGNORECASE,
)

CANCELLATION_PATTERN = re.compile(r"اتلغ|ملغ|اتاجل|اتأجل|تاجيل|تأجيل", re.IGNORECASE)

ANNOUNCEMENT_PATTERN = re.compile(
    r"(?:اتلغي|ملغي|الغاء|إلغاء|اتاجل|اتأجل|تاجيل|تأجيل|"
    r"مفيش\s+(?:محاضره|سكشن|لاب|معمل|توتوريال|كويز)|اتغير|اتنقل|تعديل\s+(?:موعد|ميعاد|الجدول|القاعه)|"
    r"تنبيه|ملاحظه\s+مهمه|اعلان\s+هام|مهم\s+جدا|هام\s+جدا|(?:الدكتور|المعيد)\s+(?:قال|بلغ|نزل|رفع|اجل|لغي)|"
    r"(?:المحاضره|السكشن|اللاب)\s+(?:بقيت|بقت|بقي|اتنقلت|اتلغت|اتاجلت|اونلاين|في\s+قاعه|في\s+مدرج)|"
    r"cancelled|canceled|postponed|rescheduled|important\s+notice|announcement|reminder)",
    re.IGNORECASE,
)

DECISION_PATTERN = re.compile(
    r"(?:اتفقنا|قررنا|خلاص\s+هن|القرار\s+(?:النهائي|ان|هو|:)|ماشي\s+هن|وافقنا|الدكتور\s+وافق|اللجنه\s+وافقت|we\s+agreed|decided\s+to)",
    re.IGNORECASE,
)

REQUEST_PATTERN = re.compile(
    r"(?:حد\s+(?:عنده|معاه|يبعت|يقدر|يعرف|رسم|حل|يراجع|يشرح)|ممكن\s+(?:حد|تبعت|تشرح|تساعد|تقول|ترفع|تصور)|"
    r"مين\s+(?:عنده|معاه|يقدر|يعرف|فاضي|خلص)|ابعتلنا|ابعتولي|يبعتلي|يبعتهالي|لو\s+حد\s+معاه|"
    r"محتاج\s+|عايز\s+(?:ملخص|سلايدات|شيت|الشيت|الكتاب|اللينك|pdf|الملف)|"
    r"anyone\s+(?:have|has|can)|can\s+someone|could\s+someone|please\s+send|does\s+anyone)",
    re.IGNORECASE,
)

ACADEMIC_TOPIC_PATTERN = re.compile(
    r"(?:اسايمنت|كويز|امتحان|ميدتيرم|ميد\b|فاينل|شيت|ريبورت|مشروع|بروجكت|بروجيكت|لاب\b|معمل|برزنتيشن|تسليم|واجب|"
    r"لوحه|رسومات|تكليف|assignment|quiz|exam|midterm|final|report|project|lab|sheet|deadline|due|submit)",
    re.IGNORECASE,
)

DECISION_VERB_PATTERN = re.compile(
    r"(?:اتفق|قرر|هنعمل|هنشتغل|هنبعت|هنقسم|هنجرب|هناجل|هنأجل|هنروح|هنذاكر|هنختار|هنبدا|هنستخدم|هنسلم|وافق|القرار|decided|agreed)",
    re.IGNORECASE,
)

QUESTION_ACADEMIC_PATTERN = re.compile(
    r"كويز|اسايمنت|امتحان|شيت|ميدتيرم|تسليم|محاضره|سكشن|لاب|دكتور|ملخص|سلايدات",
    re.IGNORECASE,
)

FORWARDED_ACADEMIC_PATTERN = re.compile(
    r"دكتور|محاضره|معمل|سكشن|امتحان|ماده|كورس|تسجيل|توزيع|درجات|موقع|لينك|المنصه",
    re.IGNORECASE,
)

STUDY_DOMAINS = (
    "canvas", "instructure.com", "drive.google.com", "docs.google.com",
    "classroom.google.com", "youtu.be", "youtube.com", "github.com",
    "vercel.app", "netlify.app", "notion.so", "outlook.", "teams.microsoft.com",
)


def extract_course_codes(text, reply_text=""):
    found_codes = []
    for source_text in (text, reply_text):
        if not source_text:
            continue
        sanitized = MENTION_PATTERN.sub(" ", URL_PATTERN.sub(" ", source_text))
        for match in COURSE_CODE_PATTERN.finditer(sanitized):
            raw_prefix = match.group(1).upper()
            normalized_prefix = COURSE_PREFIX_ALIASES.get(raw_prefix, raw_prefix)
            course_code = f"{normalized_prefix}{match.group(2)}"
            if course_code not in found_codes:
                found_codes.append(course_code)
    if not found_codes and text:
        normalized_text = normalize_arabic_letters(text.lower())
        for pattern, department_code in ARABIC_COURSE_PATTERNS:
            if pattern.search(normalized_text) and department_code not in found_codes:
                found_codes.append(department_code)
    return found_codes


def is_noise_message(message):
    if message.get("is_system") or message.get("is_deleted"):
        return True
    raw_text = (message.get("text") or "").strip()
    if not raw_text or raw_text == "[Contact]" or not URL_PATTERN.sub("", raw_text).strip():
        return True
    cleaned_message = clean_text(raw_text)
    is_laughter = bool(re.fullmatch(r"[هح]+", cleaned_message.replace(" ", "")))
    return len(cleaned_message) <= 2 or cleaned_message in FILLER_MESSAGES or is_laughter


def classify_college_message(message, predicted_label, confidence, class_probabilities):
    text = message.get("text", "")
    normalized_raw = normalize_arabic_letters(normalize_digits(text.lower()))
    cleaned_message = clean_text(text)
    word_count = len(cleaned_message.split())
    is_question = bool(QUESTION_PATTERN.search(normalized_raw) or QUESTION_PATTERN.search(cleaned_message))

    if REQUEST_PATTERN.search(cleaned_message):
        return "request", max(class_probabilities.get("request", 0.0), 0.75)
    if is_question:
        if predicted_label in ("request", "deadline") or QUESTION_ACADEMIC_PATTERN.search(cleaned_message):
            return "request", max(class_probabilities.get("request", 0.0), 0.65)
        return "chatter", confidence
    if DEADLINE_PATTERN.search(cleaned_message) and not CANCELLATION_PATTERN.search(cleaned_message):
        return "deadline", max(class_probabilities.get("deadline", 0.0), 0.80)
    if ANNOUNCEMENT_PATTERN.search(cleaned_message):
        return "announcement", max(confidence, 0.78)
    if (
        predicted_label == "deadline"
        and class_probabilities.get("deadline", 0.0) >= 0.78
        and word_count >= 3
        and ACADEMIC_TOPIC_PATTERN.search(cleaned_message)
    ):
        return "deadline", class_probabilities["deadline"]
    if DECISION_PATTERN.search(cleaned_message):
        return "decision", max(class_probabilities.get("decision", 0.0), 0.75)
    if (
        predicted_label == "decision"
        and class_probabilities.get("decision", 0.0) >= 0.78
        and word_count >= 4
        and DECISION_VERB_PATTERN.search(cleaned_message)
    ):
        return "decision", class_probabilities["decision"]
    if predicted_label == "request" and class_probabilities.get("request", 0.0) >= 0.60 and word_count >= 3:
        return "request", class_probabilities["request"]
    if message.get("forwarded") and word_count >= 8 and FORWARDED_ACADEMIC_PATTERN.search(cleaned_message):
        return "announcement", 0.70
    return "chatter", confidence


def categorize_link(url):
    parsed_url = urlparse(url)
    host = parsed_url.netloc.lower()
    path = parsed_url.path.lower()
    if "chat.whatsapp.com" in host or "wa.me" in host:
        return "whatsapp"
    if (
        "forms.gle" in host
        or "forms.cloud.microsoft" in host
        or "forms.office.com" in host
        or ("docs.google.com" in host and "/forms" in path)
    ):
        return "form"
    if any(domain in host for domain in STUDY_DOMAINS):
        return "study"
    return "other"


def filter_messages(messages, days=None, since=None, until=None, course=None):
    filtered_messages = list(messages)
    if not filtered_messages:
        return []
    if days and days > 0:
        latest_timestamp = max(dt.datetime.fromisoformat(message["ts"]) for message in filtered_messages)
        cutoff_timestamp = latest_timestamp - dt.timedelta(days=days)
        filtered_messages = [
            message for message in filtered_messages
            if dt.datetime.fromisoformat(message["ts"]) >= cutoff_timestamp
        ]
    if since:
        since_date = dt.date.fromisoformat(since)
        filtered_messages = [
            message for message in filtered_messages
            if dt.datetime.fromisoformat(message["ts"]).date() >= since_date
        ]
    if until:
        until_date = dt.date.fromisoformat(until)
        filtered_messages = [
            message for message in filtered_messages
            if dt.datetime.fromisoformat(message["ts"]).date() <= until_date
        ]
    if course:
        target_course = course.upper().strip()
        filtered_messages = [
            message for message in filtered_messages
            if any(
                code == target_course or code.startswith(target_course)
                for code in extract_course_codes(
                    f"{message.get('text', '')} {' '.join(message.get('documents', []))}",
                    (message.get("reply_to") or {}).get("text", ""),
                )
            )
        ]
    return filtered_messages


def build_basic_digest(messages, classifier_model):
    sections = {section_name: [] for section_name in BASIC_SECTIONS}
    seen_keys = set()
    predicted_labels = classifier_model.predict([message["text"] for message in messages])
    for message, label in zip(messages, predicted_labels):
        dedup_key = (label, clean_text(message["text"]))
        if label not in sections or dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        item = {
            "id": message["id"],
            "sender": message["sender"],
            "ts": message["ts"],
            "text": message["text"],
            "label": label,
        }
        if label == "deadline":
            item["due"] = resolve_datetime(message["text"], dt.datetime.fromisoformat(message["ts"]))
        sections[label].append(item)
    sections["deadline"].sort(key=lambda item: item["due"]["datetime"] or "9999")
    return sections


def build_college_digest(messages, classifier_model, metadata=None):
    metadata = metadata or {"title": "College Chat Digest", "export_date": None}
    sections = {"deadlines": [], "announcements": [], "decisions": [], "requests": []}
    documents_by_name = {}
    links_by_category = {category: {} for category in ("form", "study", "whatsapp", "other")}
    sender_counts = collections.Counter()
    day_counts = collections.Counter()
    course_counts = collections.Counter()
    skipped_counts = collections.Counter()
    candidate_messages = []

    for message in messages:
        if message.get("is_system") or message.get("is_deleted"):
            skipped_counts["system" if message.get("is_system") else "deleted"] += 1
            continue
        sender_counts[message["sender"]] += 1
        day_counts[message["ts"][:10]] += 1
        reply_text = (message.get("reply_to") or {}).get("text", "")
        combined_text = f"{message.get('text', '')} {' '.join(message.get('documents', []))}"
        course_codes = extract_course_codes(combined_text, reply_text)
        for code in course_codes:
            if len(code) >= 5:
                course_counts[code] += 1

        for document_name in message.get("documents", []):
            normalized_key = document_name.lower()
            if normalized_key not in documents_by_name:
                documents_by_name[normalized_key] = {
                    "name": document_name,
                    "courses": extract_course_codes(document_name, f"{message.get('text', '')} {reply_text}"),
                    "sender": message["sender"],
                    "ts": message["ts"],
                    "id": message["id"],
                    "count": 1,
                }
            else:
                documents_by_name[normalized_key]["count"] += 1

        for url in message.get("links", []):
            category = categorize_link(url)
            if url not in links_by_category[category]:
                text_without_url = URL_PATTERN.sub("", message.get("text", ""))
                text_without_tag = re.sub(r"\[Document\]\s*", "", text_without_url, flags=re.IGNORECASE)
                context = re.sub(r"\s+", " ", text_without_tag).strip()[:120]
                links_by_category[category][url] = {
                    "url": url,
                    "context": context,
                    "courses": course_codes,
                    "sender": message["sender"],
                    "ts": message["ts"],
                    "id": message["id"],
                    "count": 1,
                }
            else:
                links_by_category[category][url]["count"] += 1

        if is_noise_message(message):
            skipped_counts["noise_or_media"] += 1
        else:
            candidate_messages.append((message, course_codes))

    candidate_texts = [message["text"] for message, _ in candidate_messages]
    if candidate_texts and hasattr(classifier_model, "predict_proba"):
        probability_rows = classifier_model.predict_proba(candidate_texts)
        model_classes = list(classifier_model.classes_)
        predictions = [
            (
                model_classes[int(probabilities.argmax())],
                float(probabilities.max()),
                dict(zip(model_classes, map(float, probabilities))),
            )
            for probabilities in probability_rows
        ]
    else:
        raw_predictions = classifier_model.predict(candidate_texts) if candidate_texts else []
        predictions = [(label, 1.0, {label: 1.0}) for label in raw_predictions]

    if metadata.get("export_date"):
        reference_date = dt.datetime.fromisoformat(metadata["export_date"]).date()
    elif messages:
        reference_date = max(dt.datetime.fromisoformat(message["ts"]).date() for message in messages)
    else:
        reference_date = None

    label_to_section = {
        "deadline": "deadlines",
        "announcement": "announcements",
        "decision": "decisions",
        "request": "requests",
    }
    seen_keys = set()

    for (message, course_codes), (ml_label, ml_confidence, class_probabilities) in zip(candidate_messages, predictions):
        final_label, final_confidence = classify_college_message(
            message, ml_label, ml_confidence, class_probabilities
        )
        if final_label not in label_to_section:
            skipped_counts["chatter"] += 1
            continue
        dedup_key = (final_label, clean_text(message["text"]))
        if dedup_key in seen_keys:
            skipped_counts["duplicate"] += 1
            continue
        seen_keys.add(dedup_key)

        item = {
            "id": message["id"],
            "sender": message["sender"],
            "ts": message["ts"],
            "text": re.sub(r"\s+", " ", message["text"]).strip(),
            "courses": course_codes,
            "confidence": round(final_confidence, 2),
            "forwarded": bool(message.get("forwarded", False)),
        }
        if final_label == "deadline":
            due_info = resolve_datetime(message["text"], dt.datetime.fromisoformat(message["ts"]))
            due_info["is_past"] = bool(
                due_info["found"] and reference_date and dt.date.fromisoformat(due_info["date"]) < reference_date
            )
            item["due"] = due_info
        sections[label_to_section[final_label]].append(item)

    def deadline_sort_key(item):
        due_info = item["due"]
        if due_info["found"] and not due_info["is_past"]:
            return (0, due_info["datetime"])
        if not due_info["found"]:
            return (1, item["ts"])
        return (2, due_info["datetime"])

    sections["deadlines"].sort(key=deadline_sort_key)
    for section_key in ("announcements", "decisions", "requests"):
        sections[section_key].sort(key=lambda item: item["ts"], reverse=True)

    documents = sorted(documents_by_name.values(), key=lambda doc: doc["ts"], reverse=True)
    links = {
        category: sorted(url_map.values(), key=lambda link: link["ts"], reverse=True)
        for category, url_map in links_by_category.items()
    }
    first_timestamp = min((message["ts"] for message in messages), default="")
    last_timestamp = max((message["ts"] for message in messages), default="")

    return {
        "meta": metadata,
        "stats": {
            "total_messages": len(messages),
            "active_days": len(day_counts),
            "unique_senders": len(sender_counts),
            "date_range": f"{first_timestamp[:10]} -> {last_timestamp[:10]}" if first_timestamp else "empty",
            "reference_date": str(reference_date) if reference_date else None,
            "top_courses": course_counts.most_common(10),
            "busiest_days": day_counts.most_common(5),
            "documents_count": len(documents),
            "links_count": sum(len(items) for items in links.values()),
            "skipped": dict(skipped_counts),
        },
        "sections": sections,
        "documents": documents,
        "links": links,
    }


def format_pretty_date(iso_timestamp):
    moment = dt.datetime.fromisoformat(iso_timestamp)
    date_part = moment.strftime("%a %d %b %Y")
    return date_part if iso_timestamp.endswith("T00:00") else date_part + moment.strftime(", %H:%M")


def format_basic_digest(sections, title="Class Chat Digest"):
    lines = [title, "=" * len(title), ""]
    for section_name in BASIC_SECTIONS:
        items = sections[section_name]
        lines.append(f"{BASIC_SECTION_TITLES[section_name]} ({len(items)})")
        if not items:
            lines.append("  (none)")
        for item in items:
            lines.append(f"- [{item['id']}] {item['sender']}: {item['text']}")
            if section_name == "deadline":
                due_info = item["due"]
                if due_info["found"]:
                    lines.append(
                        f'    due: {format_pretty_date(due_info["datetime"])}   (from "{due_info["expression"]}")'
                    )
                else:
                    lines.append("    due: no date found - check the message")
        lines.append("")
    return "\n".join(lines)


def limit_items(items, max_items):
    if max_items and max_items > 0:
        return items[:max_items], max(0, len(items) - max_items)
    return items, 0


def truncate_text(text, max_length=220):
    return text if len(text) <= max_length else text[: max_length - 1].rstrip() + "…"


def format_item_tags(item):
    tag_parts = []
    if item.get("courses"):
        tag_parts.append("`" + "` `".join(item["courses"][:3]) + "`")
    if item.get("forwarded"):
        tag_parts.append("forwarded")
    return (" · " + " ".join(tag_parts)) if tag_parts else ""


def format_college_markdown(digest, limit=25, include_wa_links=False):
    stats = digest["stats"]
    sections = digest["sections"]
    documents = digest["documents"]
    links = digest["links"]
    upcoming_deadlines = [item for item in sections["deadlines"] if not item["due"].get("is_past")]
    past_deadlines = [item for item in sections["deadlines"] if item["due"].get("is_past")]

    lines = [
        f"# {digest['meta'].get('title') or 'College Digest'} — Digest",
        "",
        f"> **Range:** {stats['date_range']} ({stats['active_days']} active days) · "
        f"**Messages:** {stats['total_messages']:,} · "
        f"**Members:** {stats['unique_senders']} · "
        f"**Files:** {stats['documents_count']} · "
        f"**Links:** {stats['links_count']}",
        "",
    ]
    if stats["top_courses"]:
        course_badges = ", ".join(f"`{course}` ({count})" for course, count in stats["top_courses"][:8])
        lines += [f"**Top courses:** {course_badges}", ""]

    lines += [f"## Deadlines & Exams ({len(sections['deadlines'])})", ""]
    if not sections["deadlines"]:
        lines += ["_No confirmed deadlines found._", ""]
    deadline_groups = (
        ("Upcoming & Undated", upcoming_deadlines, False),
        (f"Past (before {stats['reference_date']})", past_deadlines, True),
    )
    for group_title, group_items, is_past in deadline_groups:
        if not group_items:
            continue
        shown_items, remaining_count = limit_items(group_items, limit)
        lines += [f"### {group_title}", ""]
        for item in shown_items:
            due_info = item["due"]
            if is_past:
                due_label = f"~~{format_pretty_date(due_info['datetime'])}~~"
            elif due_info["found"]:
                due_label = f'**{format_pretty_date(due_info["datetime"])}** _(from "{due_info["expression"]}")_'
            else:
                due_label = "_no date detected_"
            lines.append(
                f"- {due_label}{format_item_tags(item)} — `[{item['id']}]` **{item['sender']}** "
                f"({item['ts'][:10]}): {truncate_text(item['text'])}"
            )
        if remaining_count:
            lines.append(f"- _…and {remaining_count} more._")
        lines.append("")

    section_headings = (
        ("announcements", "Announcements & Schedule Changes"),
        ("decisions", "Decisions"),
        ("requests", "Requests & Questions"),
    )
    for section_key, heading in section_headings:
        lines += [f"## {heading} ({len(sections[section_key])})", ""]
        shown_items, remaining_count = limit_items(sections[section_key], limit)
        if shown_items:
            for item in shown_items:
                lines.append(
                    f"- `[{item['id']}]` **{item['ts'][:10]}** · **{item['sender']}**"
                    f"{format_item_tags(item)}: {truncate_text(item['text'])}"
                )
        else:
            lines.append("_None._")
        if remaining_count:
            lines.append(f"- _…and {remaining_count} more._")
        lines.append("")

    lines += [f"## Shared Files & Documents ({len(documents)})", ""]
    if documents:
        shown_docs, remaining_docs = limit_items(documents, limit)
        lines += ["| File | Course | Shared By | Date | Times |", "|---|---|---|---|---:|"]
        for document in shown_docs:
            safe_name = document["name"].replace("|", "/")
            courses_text = ", ".join(document["courses"][:2]) or "—"
            lines.append(
                f"| `{safe_name}` | {courses_text} | {document['sender']} | {document['ts'][:10]} | {document['count']} |"
            )
        if remaining_docs:
            lines.append(f"\n_…and {remaining_docs} more files._")
    else:
        lines.append("_No documents shared._")
    lines.append("")

    lines += ["## Important Links & Forms", ""]
    link_groups = [("Forms & Surveys", links["form"]), ("Study & Course Links", links["study"])]
    if include_wa_links:
        link_groups.append(("WhatsApp Group Links", links["whatsapp"]))
    for group_title, group_links in link_groups:
        if not group_links:
            continue
        shown_links, remaining_links = limit_items(group_links, limit)
        lines += [f"### {group_title} ({len(group_links)})", ""]
        for link in shown_links:
            course_tag = f" `{' '.join(link['courses'][:2])}`" if link["courses"] else ""
            context_suffix = f" — {truncate_text(link['context'], 100)}" if link["context"] else ""
            lines.append(f"- {link['url']}{course_tag} ({link['ts'][:10]}, {link['sender']}){context_suffix}")
        if remaining_links:
            lines.append(f"- _…and {remaining_links} more._")
        lines.append("")
    if not include_wa_links and links["whatsapp"]:
        lines += [f"> _Skipped {len(links['whatsapp'])} WhatsApp invite links._", ""]
    return "\n".join(lines)


def load_classifier_model(model_path=None):
    target_path = model_path or os.path.join(RESULTS_DIR, "model.joblib")
    if os.path.exists(target_path):
        return joblib.load(target_path)
    from classify import load_jsonl, train_classifiers
    training_rows = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
    return train_classifiers(training_rows)["TF-IDF + LogisticRegression"]


def main():
    parser = argparse.ArgumentParser(description="Summarize a college WhatsApp chat")
    parser.add_argument("--chat", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--format", "-f", choices=["md", "txt", "json"], default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--since", default=None)
    parser.add_argument("--until", default=None)
    parser.add_argument("--course", default=None)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--include-wa-links", action="store_true")
    arguments = parser.parse_args()

    messages, metadata = load_chat_with_metadata(arguments.chat)
    messages = filter_messages(messages, arguments.days, arguments.since, arguments.until, arguments.course)
    if not messages:
        print("No messages matched.")
        return

    classifier_model = load_classifier_model(arguments.model)
    output_extension = os.path.splitext(arguments.output or "")[1].lower()
    if arguments.format:
        output_format = arguments.format
    elif output_extension == ".json":
        output_format = "json"
    elif output_extension == ".txt":
        output_format = "txt"
    elif metadata["source_format"] != "jsonl" or output_extension == ".md":
        output_format = "md"
    else:
        output_format = "txt"

    if metadata["source_format"] == "jsonl" and output_format == "txt" and not (arguments.course or arguments.days):
        header = f"Class Chat Digest  {messages[0]['ts'][:10]} -> {messages[-1]['ts'][:10]}  ({len(messages)} messages)"
        rendered_output = format_basic_digest(build_basic_digest(messages, classifier_model), header)
    else:
        digest = build_college_digest(messages, classifier_model, metadata)
        if output_format == "json":
            rendered_output = json.dumps(digest, ensure_ascii=False, indent=2)
        else:
            rendered_output = format_college_markdown(digest, arguments.limit, arguments.include_wa_links)
            if output_format == "txt":
                rendered_output = re.sub(r"^#{1,3}\s*", "", rendered_output, flags=re.MULTILINE)
                rendered_output = rendered_output.replace("**", "").replace("~~", "")

    if arguments.output:
        os.makedirs(os.path.dirname(os.path.abspath(arguments.output)), exist_ok=True)
        with open(arguments.output, "w", encoding="utf-8") as output_file:
            output_file.write(rendered_output)
        print(f"Wrote {arguments.output} ({len(messages)} messages, format={output_format})")
    else:
        print(rendered_output)


if __name__ == "__main__":
    main()
