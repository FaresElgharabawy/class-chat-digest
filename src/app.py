#Made By Ai
import os
import sys

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from digest import build_college_digest, filter_messages, format_college_markdown, load_classifier_model
from parse_chat import parse_jsonl_text, parse_whatsapp_markdown, parse_whatsapp_text

STATIC_DIR = os.path.join(SRC_DIR, "static")
app = FastAPI(title="College WhatsApp Chat Digest")
cached_model = None


def get_classifier_model():
    global cached_model
    if cached_model is None:
        cached_model = load_classifier_model()
    return cached_model


def parse_uploaded_chat(filename, content):
    extension = os.path.splitext(filename)[1].lower()
    if extension == ".jsonl" or content.lstrip().startswith("{"):
        return parse_jsonl_text(content, filename)
    if extension in (".md", ".markdown") or "# WhatsApp Chat Export:" in content[:200]:
        return parse_whatsapp_markdown(content, filename)
    return parse_whatsapp_text(content, filename)


@app.get("/api/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/digest")
async def create_digest(
    file: UploadFile = File(...),
    days: str = Form(""),
    course: str = Form(""),
    since: str = Form(""),
    until: str = Form(""),
    limit: str = Form("50"),
    include_wa_links: str = Form("false"),
):
    filename = file.filename or "chat.md"
    extension = os.path.splitext(filename)[1].lower()
    if extension not in (".md", ".markdown", ".txt", ".jsonl"):
        raise HTTPException(400, "Please upload a .md, .txt, or .jsonl file.")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(400, "The uploaded file is empty.")

    try:
        messages, metadata = parse_uploaded_chat(filename, raw_bytes.decode("utf-8-sig"))
    except Exception as error:
        raise HTTPException(400, f"Could not parse chat file: {error}")
    if not messages:
        raise HTTPException(400, "No messages found in this file.")

    days_limit = int(days) if days.strip().isdigit() and int(days) > 0 else None
    item_limit = int(limit) if limit.strip().isdigit() else 50
    include_whatsapp = include_wa_links.lower() in ("true", "1", "on", "yes")
    course_filter = course.strip() or None

    try:
        filtered_messages = filter_messages(
            messages,
            days=days_limit,
            since=since.strip() or None,
            until=until.strip() or None,
            course=course_filter,
        )
    except ValueError as error:
        raise HTTPException(400, f"Invalid date filter: {error}")

    if not filtered_messages:
        return JSONResponse({"empty": True, "message": "No messages matched your filters."})

    digest = build_college_digest(filtered_messages, get_classifier_model(), metadata)
    digest.update(
        markdown=format_college_markdown(digest, limit=item_limit, include_wa_links=include_whatsapp),
        empty=False,
        filters={"days": days_limit, "course": course_filter, "include_wa_links": include_whatsapp},
    )
    return JSONResponse(digest)


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    print(f"\nCollege WhatsApp Chat Digest -> http://127.0.0.1:{port}\n")
    uvicorn.run(app, host="127.0.0.1", port=port)
