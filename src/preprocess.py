#Made By Ahmed Mohamed
import re

DIACRITICS_PATTERN = re.compile("[\u064B-\u0652\u0670\u0640]")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
EMOJI_PATTERN = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F\u2B00-\u2BFF]")
REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
WHITESPACE_PATTERN = re.compile(r"\s+")
DIGIT_TRANSLATION_TABLE = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

ARABIZI_DICTIONARY = {
    "2na": "انا", "ana": "انا", "enta": "انت", "enty": "انتي", "anti": "انتي",
    "7aga": "حاجه", "7agaat": "حاجات", "3ayez": "عايز", "3awez": "عايز",
    "3ayza": "عايزه", "mesh": "مش", "msh": "مش", "el": "ال", "ya3ni": "يعني",
    "kda": "كده", "keda": "كده", "ezay": "ازاي", "fe": "في", "fi": "في",
    "momken": "ممكن", "law": "لو", "3la": "على", "3an": "عن", "mn": "من",
    "b2a": "بقا", "bokra": "بكره", "bukra": "بكره", "delwa2ty": "دلوقتي",
    "shan": "عشان", "3ashan": "عشان", "khalas": "خلاص", "tayeb": "طيب",
    "sa7": "صح", "m3aya": "معايا", "ma3aya": "معايا", "wla": "ولا",
    "hwa": "هو", "howa": "هو", "heya": "هي", "eh": "ايه", "leeh": "ليه",
    "fen": "فين", "fein": "فين", "emta": "امتى", "so2al": "سؤال",
    "so'al": "سؤال", "kam": "كم", "3andena": "عندنا", "elnharda": "النهارده",
    "tasleem": "تسليم", "ma3lish": "معلش", "shokran": "شكرا", "tamam": "تمام",
    "yabny": "يبني", "yagma3a": "ياجماعه", "gama3a": "جماعه",
}

COLLOQUIAL_VARIANTS = [
    (re.compile(r"\b[ا]*سيمنت\b"), "اسايمنت"),
    (re.compile(r"\bاسايمنتات\b"), "اسايمنت"),
    (re.compile(r"\bانهارد[هة]\b"), "النهارده"),
    (re.compile(r"\bالانتين\b"), "الاتنين"),
    (re.compile(r"\b(?:كانفس|كنفس|كانفاس|كنفاس|كانڤس|كنڤس)\b"), "canvas"),
    (re.compile(r"\bتوتوريل\b"), "توتوريال"),
    (re.compile(r"\bفيزيا\b"), "فيزياء"),
    (re.compile(r"\bكيميا\b"), "كيمياء"),
    (re.compile(r"\bازاكر\b"), "اذاكر"),
]


def normalize_digits(text):
    return text.translate(DIGIT_TRANSLATION_TABLE)


def normalize_arabic_letters(text):
    text = DIACRITICS_PATTERN.sub("", text)
    for source_char, target_char in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        text = text.replace(source_char, target_char)
    return text


def clean_text(text):
    without_urls = URL_PATTERN.sub(" ", text.lower())
    without_mentions = MENTION_PATTERN.sub(" ", without_urls)
    without_emojis = EMOJI_PATTERN.sub(" ", without_mentions)
    normalized = normalize_arabic_letters(normalize_digits(without_emojis))
    arabizi_replaced = " ".join(ARABIZI_DICTIONARY.get(word, word) for word in normalized.split())
    collapsed = REPEATED_CHAR_PATTERN.sub(r"\1", arabizi_replaced)
    for pattern, replacement in COLLOQUIAL_VARIANTS:
        collapsed = pattern.sub(replacement, collapsed)
    punctuation_stripped = re.sub(r"[^\w\s]", " ", collapsed)
    return WHITESPACE_PATTERN.sub(" ", punctuation_stripped).strip()


def tokenize_text(text):
    return clean_text(text).split()
