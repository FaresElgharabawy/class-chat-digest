#Made By Fares Hisham
import datetime as dt
import re

from preprocess import DIACRITICS_PATTERN, WHITESPACE_PATTERN, normalize_arabic_letters, normalize_digits

WEEKDAY_MAP = {
    "السبت": 5, "الاحد": 6, "الاتنين": 0, "الاثنين": 0, "الانتين": 0,
    "التلات": 1, "الثلاث": 1, "الثلاثاء": 1, "الاربع": 2, "الاربعاء": 2,
    "الخميس": 3, "الجمعه": 4,
    "saturday": 5, "sunday": 6, "monday": 0, "tuesday": 1,
    "wednesday": 2, "thursday": 3, "friday": 4,
}

NEXT_WEEK_MODIFIERS = (
    "الجاي", "الجاية", "الجايه", "القادم", "القادمه",
    "اللي جاي", "اللي جاية", "اللي جايه", "next",
)

MONTH_MAP = {
    "يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "مايو": 5, "يونيو": 6,
    "يوليو": 7, "اغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

MONTH_PATTERN_TEXT = "|".join(MONTH_MAP)
AM_MARKERS = ("الصبح", "صباحا", "الفجر", "am")
PM_MARKERS = ("بليل", "بالليل", "مساء", "العصر", "بعد الظهر", "بالعشي", "pm")


def find_date_expression(normalized_text):
    numeric_match = re.search(
        r"\b(\d{1,2})\s*[/\-.]\s*(\d{1,2})(?:\s*[/\-.]\s*(\d{2,4}))?\b",
        normalized_text,
    )
    if numeric_match:
        day_number = int(numeric_match.group(1))
        month_number = int(numeric_match.group(2))
        year_number = int(numeric_match.group(3)) if numeric_match.group(3) else None
        if year_number and year_number < 100:
            year_number += 2000
        if 1 <= day_number <= 31 and 1 <= month_number <= 12:
            return ("ymd", day_number, month_number, year_number), numeric_match.group(0), "high"

    day_first_match = re.search(rf"\b(\d{{1,2}})\s*({MONTH_PATTERN_TEXT})\b", normalized_text)
    if day_first_match:
        day_number = int(day_first_match.group(1))
        month_number = MONTH_MAP[day_first_match.group(2)]
        return ("ymd", day_number, month_number, None), day_first_match.group(0), "high"

    month_first_match = re.search(rf"\b({MONTH_PATTERN_TEXT})\s*(\d{{1,2}})\b", normalized_text)
    if month_first_match:
        day_number = int(month_first_match.group(2))
        month_number = MONTH_MAP[month_first_match.group(1)]
        return ("ymd", day_number, month_number, None), month_first_match.group(0), "high"

    if "بعد بكره" in normalized_text or "day after tomorrow" in normalized_text:
        return ("offset", 2), "بعد بكره", "high"
    if "بكره" in normalized_text or "غدا" in normalized_text or re.search(r"\b(?:tomorrow|bokra|bukra|tmrw)\b", normalized_text):
        matched_word = "غدا" if "غدا" in normalized_text else "بكره"
        return ("offset", 1), matched_word, "high"
    if "النهارده" in normalized_text or "انهارده" in normalized_text or re.search(r"\b(?:today|tonight)\b", normalized_text):
        return ("offset", 0), "النهارده", "high"
    if "امبارح" in normalized_text or re.search(r"\byesterday\b", normalized_text):
        return ("offset", -1), "امبارح", "high"

    for offset_pattern in (r"بعد\s+(\d+)\s*(?:يوم|ايام)", r"\bin\s+(\d+)\s*days?\b"):
        offset_match = re.search(offset_pattern, normalized_text)
        if offset_match:
            return ("offset", int(offset_match.group(1))), offset_match.group(0), "high"

    if "بعد يومين" in normalized_text:
        return ("offset", 2), "بعد يومين", "high"
    if "بعد اسبوع" in normalized_text or "الاسبوع الجاي" in normalized_text or "next week" in normalized_text:
        return ("offset", 7), "الاسبوع الجاي", "medium"

    for weekday_name, weekday_index in WEEKDAY_MAP.items():
        if weekday_name.isascii():
            weekday_match = re.search(rf"\b(next\s+)?{weekday_name}\b", normalized_text)
            if weekday_match:
                return ("weekday", weekday_index, bool(weekday_match.group(1))), weekday_match.group(0).strip(), "high"
        elif weekday_name in normalized_text:
            start_index = normalized_text.index(weekday_name) + len(weekday_name)
            following_slice = normalized_text[start_index: start_index + 12]
            is_next_week = any(modifier in following_slice for modifier in NEXT_WEEK_MODIFIERS)
            return ("weekday", weekday_index, is_next_week), weekday_name, "high"

    return None, None, None


def find_time_expression(normalized_text):
    if "اخر اليوم" in normalized_text or "eod" in normalized_text:
        return 23, 59, "آخر اليوم", "end of day"
    if "بعد نص ساعه" in normalized_text:
        return "plus", 30, "بعد نص ساعة", None
    if re.search(r"بعد\s+ساعه", normalized_text):
        return "plus", 60, "بعد ساعة", None

    time_patterns = [
        (r"الساعه\s*(\d{1,2})(?::(\d{2}))?\s*(الصبح|صباحا|الفجر|am|بليل|بالليل|مساء|العصر|بعد الظهر|pm)?", False),
        (r"\b(\d{1,2}):(\d{2})\s*(am|pm)?", False),
        (r"\b(\d{1,2})\s*(am|pm)\b", True),
    ]

    hour = None
    minute = None
    period_marker = ""
    matched_expression = None

    for pattern_text, hour_only in time_patterns:
        time_match = re.search(pattern_text, normalized_text)
        if time_match:
            hour = int(time_match.group(1))
            minute = 0 if hour_only else int(time_match.group(2) or 0)
            period_marker = (time_match.group(2) if hour_only else time_match.group(3)) or ""
            matched_expression = time_match.group(0).strip()
            break

    if hour is None:
        return None, None, None, None

    note = None
    if period_marker in AM_MARKERS:
        hour = 0 if hour == 12 else hour
    elif period_marker in PM_MARKERS:
        hour = hour + 12 if hour < 12 else hour
    elif 1 <= hour <= 8:
        hour += 12
        note = "no am/pm, assumed evening"
    else:
        note = "no am/pm"

    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return hour, minute, matched_expression, note
    return None, None, None, None


def resolve_datetime(text, reference_time):
    lowercased = normalize_digits(text.lower())
    without_diacritics = DIACRITICS_PATTERN.sub("", lowercased)
    normalized_text = WHITESPACE_PATTERN.sub(" ", normalize_arabic_letters(without_diacritics)).strip()

    date_spec, date_expression, confidence = find_date_expression(normalized_text)
    hour, minute, time_expression, time_note = find_time_expression(normalized_text)
    notes = [time_note] if time_note else []
    result = {
        "found": False,
        "date": None,
        "time": None,
        "datetime": None,
        "expression": None,
        "confidence": None,
        "notes": notes,
    }

    if hour == "plus":
        resolved_moment = reference_time + dt.timedelta(minutes=minute)
        result.update(
            found=True,
            date=str(resolved_moment.date()),
            time=resolved_moment.strftime("%H:%M"),
            datetime=resolved_moment.isoformat(timespec="minutes"),
            expression=time_expression,
            confidence="high",
        )
        return result

    resolved_date = None
    if date_spec and date_spec[0] == "ymd":
        _, day_number, month_number, year_number = date_spec
        year_number = year_number or reference_time.year
        try:
            resolved_date = dt.date(year_number, month_number, day_number)
            if resolved_date < reference_time.date() - dt.timedelta(days=30):
                resolved_date = dt.date(year_number + 1, month_number, day_number)
        except ValueError:
            return result
    elif date_spec and date_spec[0] == "offset":
        resolved_date = reference_time.date() + dt.timedelta(days=date_spec[1])
    elif date_spec and date_spec[0] == "weekday":
        day_delta = (date_spec[1] - reference_time.weekday()) % 7
        adjusted_delta = 7 if date_spec[2] and day_delta == 0 else day_delta
        resolved_date = reference_time.date() + dt.timedelta(days=adjusted_delta)

    if resolved_date and hour is not None:
        resolved_moment = dt.datetime.combine(resolved_date, dt.time(hour, minute))
        combined_expression = " ".join(part for part in (date_expression, time_expression) if part)
        result.update(
            found=True,
            date=str(resolved_date),
            time=f"{hour:02d}:{minute:02d}",
            datetime=resolved_moment.isoformat(timespec="minutes"),
            expression=combined_expression,
            confidence=confidence or "high",
        )
    elif resolved_date:
        resolved_moment = dt.datetime.combine(resolved_date, dt.time(0, 0))
        result.update(
            found=True,
            date=str(resolved_date),
            datetime=resolved_moment.isoformat(timespec="minutes"),
            expression=date_expression,
            confidence=confidence or "high",
            notes=notes + ["no time given"],
        )
    elif hour is not None:
        candidate_moment = dt.datetime.combine(reference_time.date(), dt.time(hour, minute))
        extra_day = dt.timedelta(days=1) if candidate_moment <= reference_time else dt.timedelta(0)
        resolved_date = reference_time.date() + extra_day
        resolved_moment = dt.datetime.combine(resolved_date, dt.time(hour, minute))
        result.update(
            found=True,
            date=str(resolved_date),
            time=f"{hour:02d}:{minute:02d}",
            datetime=resolved_moment.isoformat(timespec="minutes"),
            expression=time_expression,
            confidence="medium",
        )

    return result
