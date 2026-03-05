"""Claude-powered document processing: OCR, categorization, extraction."""

import base64
import json
import mimetypes
import shutil
from pathlib import Path

import anthropic

from .db import Document, FILES_DIR


CATEGORIES = {
    "auto": ["service", "repair", "tire", "insurance", "registration", "purchase"],
    "medical": ["visit", "prescription", "lab", "dental", "vision", "insurance", "bill"],
    "financial": ["receipt", "invoice", "tax", "bank", "investment", "loan", "credit"],
    "education": ["report_card", "transcript", "tuition", "enrollment", "certificate"],
    "home": ["repair", "warranty", "utility", "insurance", "purchase", "lease"],
    "insurance": ["auto", "health", "home", "life", "claim"],
    "legal": ["contract", "court", "license", "deed", "will"],
    "other": ["misc"],
}

EXTRACTION_PROMPT = """You are Paper, an AI assistant that processes and organizes physical documents.

Analyze this document image and extract the following information as JSON:

{
  "category": "<one of: auto, medical, financial, education, home, insurance, legal, other>",
  "subcategory": "<specific type within category, e.g. 'tire_service', 'doctor_visit', 'grocery_receipt'>",
  "date": "<date on the document in YYYY-MM-DD format, or null if not found>",
  "vendor": "<company/person who issued this document, e.g. 'Discount Tire', 'Kaiser Permanente', null if unclear>",
  "summary": "<single sentence describing what this document is, e.g. 'Tire replacement receipt from Discount Tire for a 2023 Chevy Bolt'>",
  "raw_text": "<all text visible in the document, preserving important details like prices, dates, names, addresses, item descriptions>",
  "tags": ["<relevant keyword tags for searching, e.g. 'tires', 'chevy', 'bolt', '2023'>"],
  "metadata": {
    "<any other important structured fields, e.g. 'total_amount': '$892.50', 'vehicle': 'Chevy Bolt', 'items': ['4x Michelin Pilot Sport tires']>"
  }
}

Be thorough with raw_text — capture everything. Be precise with dates, amounts, and proper names.
Return ONLY the JSON object, no other text."""


def _encode_image(path: Path) -> tuple[str, str]:
    """Return (base64_data, media_type) for an image file."""
    mime, _ = mimetypes.guess_type(str(path))
    if mime is None:
        suffix = path.suffix.lower()
        mime = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".pdf": "application/pdf",
        }.get(suffix, "image/jpeg")

    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, mime


def process_document(client: anthropic.Anthropic, source_path: Path) -> Document:
    """
    Send document image to Claude for OCR + extraction, return a Document.
    The file is copied into the Paper library folder.
    """
    source_path = source_path.resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"File not found: {source_path}")

    # Copy file into library storage
    dest_path = FILES_DIR / source_path.name
    # Handle name collisions
    counter = 1
    while dest_path.exists():
        dest_path = FILES_DIR / f"{source_path.stem}_{counter}{source_path.suffix}"
        counter += 1
    shutil.copy2(source_path, dest_path)

    b64_data, media_type = _encode_image(source_path)

    # Build content block based on type
    if media_type == "application/pdf":
        content = [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": b64_data,
                },
            },
            {"type": "text", "text": EXTRACTION_PROMPT},
        ]
    else:
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64_data,
                },
            },
            {"type": "text", "text": EXTRACTION_PROMPT},
        ]

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=4096,
        thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": content}],
    )

    # Find the text block (thinking blocks come first with adaptive thinking)
    text = next(
        (block.text for block in response.content if block.type == "text"), ""
    )

    # Parse JSON, strip any accidental markdown fences
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip().rstrip("```").strip()

    extracted = json.loads(text)

    return Document(
        id=None,
        filename=source_path.name,
        file_path=str(dest_path),
        category=extracted.get("category", "other"),
        subcategory=extracted.get("subcategory", "misc"),
        date=extracted.get("date"),
        vendor=extracted.get("vendor"),
        summary=extracted.get("summary", source_path.name),
        raw_text=extracted.get("raw_text", ""),
        tags=extracted.get("tags", []),
        metadata=extracted.get("metadata", {}),
    )
