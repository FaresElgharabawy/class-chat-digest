#Made By Ahmed Mohamed
import datetime as dt
import json
import os
import re

MARKDOWN_DATE_PATTERN = re.compile(r"^##\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})\s*$")
MARKDOWN_MESSAGE_PATTERN = re.compile(r"^\[(\d{1,2}:\d{2}\s*[AP]M)\]\s*(.*)$", re.IGNORECASE)
MARKDOWN_SENDER_PATTERN = re.compile(r"^\*\*(.+?):\*\*\s*(.*)$")
MARKDOWN_SYSTEM_PATTERN = re.compile(r"^__\[(.+?)\]__\s*$")
TEXT_EXPORT_MESSAGE_PATTERN = re.compile(
    r"^\[?(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}),?\s+(\d{1,2}:\d{2}(?:\s*[AP]M)?)\]?\s*(?:-\s*)?([^:]+):\s*(.*)$",
    re.IGNORECASE,
)
URL_PATTERN = re.compile(r"https?://[^\s<>)\]]+", re.IGNORECASE)
DOCUMENT_TAG_PATTERN = re.compile(
    r"\[Document\]\s*(.+?)(?=\s*\[(?:Forwarded|Image|Video|Audio|Sticker)\]|$)",
    re.IGNORECASE,
)
FORWARDED_TAG_PATTERN = re.compile(r"\[Forwarded(?:\s+many\s+times)?\]\s*", re.IGNORECASE)
ZERO_WIDTH_PATTERN = re.compile("[\u200e\u200f\u202a-\u202e\ufeff]")

MEDIA_TAG_MARKERS = (
    "[Image]",
    "[Video]",
    "[Audio]",
    "[Voice message]",
    "[Sticker]",
    "[album message]",
    "[unknown message]",
    "[message_history_notice message]",
)
DELETED_MESSAGE_MARKERS = (
    "_this message was deleted_",
    "this message was deleted",
    "you deleted this message",
)


def finalize_parsed_message(raw_message):
    raw_text = "\n".join(raw_message["body_lines"]).strip()
    is_contact_card = "[Contact:" in raw_text or "BEGIN:VCARD" in raw_text
    cleaned_body = "[Contact]" if is_contact_card else raw_text
    is_forwarded = bool(FORWARDED_TAG_PATTERN.search(cleaned_body))
    cleaned_body = FORWARDED_TAG_PATTERN.sub("", cleaned_body).strip()

    documents = [match.group(1).strip() for match in DOCUMENT_TAG_PATTERN.finditer(cleaned_body) if match.group(1).strip()]
    if documents:
        cleaned_body = DOCUMENT_TAG_PATTERN.sub("", cleaned_body).strip()
    for media_tag in MEDIA_TAG_MARKERS:
        if media_tag.lower() in cleaned_body.lower():
            cleaned_body = re.sub(re.escape(media_tag), "", cleaned_body, flags=re.IGNORECASE).strip()

    lowercased_body = cleaned_body.lower()
    is_deleted = any(marker in lowercased_body for marker in DELETED_MESSAGE_MARKERS)
    cleaned_body = "" if is_deleted else re.sub(r"[ \t]+", " ", cleaned_body).strip()

    links = list(dict.fromkeys(url.rstrip(".,;:!?\"'»›）") for url in URL_PATTERN.findall(raw_text)))
    quote_text = "\n".join(raw_message["quote_lines"]).strip().strip("_").strip()
    if ":" in quote_text:
        quoted_sender, quoted_body = quote_text.split(":", 1)
        reply_to = {"sender": quoted_sender.strip(), "text": quoted_body.strip()}
    elif quote_text:
        reply_to = {"sender": "", "text": quote_text}
    else:
        reply_to = None

    return {
        "id": raw_message["id"],
        "ts": raw_message["timestamp"],
        "sender": raw_message["sender"].strip(),
        "text": cleaned_body,
        "reply_to": reply_to,
        "forwarded": is_forwarded,
        "documents": documents,
        "links": links,
        "is_deleted": is_deleted,
        "is_system": raw_message.get("is_system", False),
    }


def parse_whatsapp_markdown(content, source_file="chat.md"):
    chat_title = os.path.splitext(os.path.basename(source_file))[0]
    export_date = None
    current_date = None
    current_message = None
    inside_quote = False
    inside_vcard = False
    messages = []
    message_counter = 0

    def flush_current_message():
        nonlocal current_message, inside_quote, inside_vcard
        if current_message:
            messages.append(finalize_parsed_message(current_message))
        current_message = None
        inside_quote = False
        inside_vcard = False

    for line in ZERO_WIDTH_PATTERN.sub("", content).splitlines():
        stripped_line = line.strip()
        if current_date is None:
            if stripped_line.startswith("# "):
                chat_title = re.sub(r"^#\s*(?:WhatsApp Chat Export:\s*)?", "", stripped_line, flags=re.IGNORECASE).strip()
                continue
            if stripped_line.lower().startswith("export date:"):
                date_value = stripped_line.split(":", 1)[1].strip()
                for date_format in ("%B %d, %Y at %I:%M %p", "%B %d, %Y"):
                    try:
                        export_date = dt.datetime.strptime(date_value, date_format).isoformat(timespec="minutes")
                        break
                    except ValueError:
                        pass
                continue
        if stripped_line == "---":
            continue

        date_header_match = MARKDOWN_DATE_PATTERN.match(stripped_line)
        if date_header_match:
            flush_current_message()
            current_date = dt.datetime.strptime(date_header_match.group(1), "%B %d, %Y").date()
            continue

        message_match = MARKDOWN_MESSAGE_PATTERN.match(line) if current_date else None
        if message_match:
            flush_current_message()
            message_counter += 1
            time_text = re.sub(r"\s+", " ", message_match.group(1).strip().upper())
            parsed_time = dt.datetime.strptime(time_text, "%I:%M %p").time()
            timestamp = dt.datetime.combine(current_date, parsed_time).isoformat(timespec="minutes")
            remainder = message_match.group(2).strip()
            system_match = MARKDOWN_SYSTEM_PATTERN.match(remainder)
            sender_match = MARKDOWN_SENDER_PATTERN.match(remainder)
            if sender_match:
                sender_name, body_text = sender_match.group(1), sender_match.group(2)
                inside_vcard = "BEGIN:VCARD" in body_text and "END:VCARD" not in body_text
                current_message = {
                    "id": f"m{message_counter:04d}",
                    "timestamp": timestamp,
                    "sender": sender_name,
                    "body_lines": [body_text] if body_text else [],
                    "quote_lines": [],
                    "is_system": False,
                }
            else:
                system_text = system_match.group(1) if system_match else remainder
                current_message = {
                    "id": f"m{message_counter:04d}",
                    "timestamp": timestamp,
                    "sender": "system",
                    "body_lines": [system_text] if system_text else [],
                    "quote_lines": [],
                    "is_system": True,
                }
            continue

        if not current_message:
            continue
        if inside_vcard:
            current_message["body_lines"].append(line)
            inside_vcard = "END:VCARD" not in line
        elif stripped_line.startswith(">"):
            inside_quote = True
            current_message["quote_lines"].append(re.sub(r"^>\s*", "", line))
        elif inside_quote and not current_message["body_lines"]:
            existing_quote = "\n".join(current_message["quote_lines"]).strip()
            if stripped_line.endswith("_"):
                current_message["quote_lines"].append(line)
                inside_quote = False
            elif existing_quote.startswith("_") and existing_quote.endswith("_") and len(existing_quote) > 2:
                inside_quote = False
                if stripped_line:
                    current_message["body_lines"].append(line)
            else:
                current_message["quote_lines"].append(line)
        else:
            if "BEGIN:VCARD" in line and "END:VCARD" not in line:
                inside_vcard = True
            if stripped_line or current_message["body_lines"]:
                current_message["body_lines"].append(line)

    flush_current_message()
    metadata = {
        "title": chat_title,
        "export_date": export_date,
        "source_format": "md",
        "source_file": os.path.basename(source_file),
    }
    return messages, metadata


def parse_whatsapp_text(content, source_file="chat.txt"):
    messages = []
    current_message = None
    message_counter = 0

    for line in ZERO_WIDTH_PATTERN.sub("", content).splitlines():
        message_match = TEXT_EXPORT_MESSAGE_PATTERN.match(line)
        timestamp = None
        if message_match:
            time_text = re.sub(r"\s+", " ", message_match.group(2).strip().upper())
            for date_format in ("%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%d/%m/%y"):
                for time_format in ("%H:%M", "%I:%M %p"):
                    try:
                        timestamp = dt.datetime.strptime(
                            f"{message_match.group(1)} {time_text}",
                            f"{date_format} {time_format}",
                        ).isoformat(timespec="minutes")
                        break
                    except ValueError:
                        pass
                if timestamp:
                    break
        if timestamp:
            if current_message:
                messages.append(finalize_parsed_message(current_message))
            message_counter += 1
            current_message = {
                "id": f"m{message_counter:04d}",
                "timestamp": timestamp,
                "sender": message_match.group(3),
                "body_lines": [message_match.group(4)],
                "quote_lines": [],
                "is_system": False,
            }
        elif current_message:
            current_message["body_lines"].append(line)

    if current_message:
        messages.append(finalize_parsed_message(current_message))
    metadata = {
        "title": os.path.splitext(os.path.basename(source_file))[0],
        "export_date": None,
        "source_format": "txt",
    }
    return messages, metadata


def parse_jsonl_text(content, source_file="chat.jsonl"):
    messages = []
    for line_index, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        message_text = record.get("text", "")
        messages.append({
            "id": record.get("id", f"m{line_index:04d}"),
            "ts": record["ts"],
            "sender": record.get("sender", "unknown"),
            "text": message_text,
            "reply_to": record.get("reply_to"),
            "forwarded": bool(record.get("forwarded", False)),
            "documents": record.get("documents", []),
            "links": [url.rstrip(".,;:!?\"'") for url in URL_PATTERN.findall(message_text)],
            "is_deleted": False,
            "is_system": False,
        })
    metadata = {
        "title": os.path.splitext(os.path.basename(source_file))[0],
        "export_date": None,
        "source_format": "jsonl",
    }
    return messages, metadata


def load_chat_with_metadata(file_path):
    with open(file_path, encoding="utf-8-sig") as chat_file:
        content = chat_file.read()
    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".jsonl" or content.lstrip().startswith("{"):
        return parse_jsonl_text(content, file_path)
    if extension in (".md", ".markdown") or "# WhatsApp Chat Export:" in content[:200]:
        return parse_whatsapp_markdown(content, file_path)
    return parse_whatsapp_text(content, file_path)


def load_chat_messages(file_path):
    messages, _ = load_chat_with_metadata(file_path)
    return messages
