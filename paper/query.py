"""Natural language query / recall against the Paper library."""

import json

import anthropic

from .db import fts_search, get_all


QUERY_SYSTEM = """You are Paper, a personal document assistant. The user has a library of scanned documents
(receipts, medical records, auto service records, report cards, etc.) that you help them find and recall.

You will be given:
1. The user's question
2. A JSON array of candidate documents from the library (with their extracted text and metadata)

Your job:
- Answer the user's question using the document data provided
- Be specific: include dates, amounts, vendor names, and other key details
- If multiple documents are relevant, summarize across them
- If no documents match, say so clearly and suggest how to search differently
- Cite which document(s) you're pulling from (use the summary or vendor + date)
- Keep answers conversational and helpful — the user is a busy adult managing life admin"""


def answer_query(
    client: anthropic.Anthropic,
    user_question: str,
    conn,
) -> str:
    """
    1. FTS search the library with keywords from the question
    2. Feed matches to Claude to compose a natural language answer
    """
    # Try FTS first; fall back to recent docs if no hits
    # Extract likely keywords for FTS (simple approach: use the raw question)
    candidates = fts_search(conn, _fts_query(user_question), limit=8)
    if not candidates:
        # Broad fallback: send recent 20 docs
        candidates = get_all(conn, limit=20)

    if not candidates:
        return "Your Paper library is empty. Add documents with `paper add <file>`."

    # Serialize candidates for context (exclude raw_text to save tokens if many docs)
    docs_for_context = []
    for doc in candidates:
        docs_for_context.append(
            {
                "id": doc["id"],
                "summary": doc["summary"],
                "category": doc["category"],
                "subcategory": doc["subcategory"],
                "date": doc["date"],
                "vendor": doc["vendor"],
                "tags": doc["tags"],
                "metadata": doc["metadata"],
                # Include a snippet of raw_text for detail
                "text_excerpt": doc["raw_text"][:2000],
            }
        )

    docs_json = json.dumps(docs_for_context, indent=2)

    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=2048,
        thinking={"type": "adaptive"},
        system=QUERY_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": f"Question: {user_question}\n\nLibrary documents:\n{docs_json}",
            }
        ],
    )

    return next(
        (block.text for block in response.content if block.type == "text"), ""
    )


def _fts_query(question: str) -> str:
    """Convert a natural language question to an FTS5 query.
    Simple approach: strip stop words and join with OR."""
    stop = {
        "when", "did", "do", "i", "my", "the", "a", "an", "is", "was",
        "how", "much", "what", "where", "who", "get", "got", "have",
        "had", "for", "on", "at", "to", "of", "in", "and", "or", "it",
        "this", "that", "which", "are", "been", "be", "can", "last",
    }
    words = [w.strip("?.,!") for w in question.lower().split()]
    keywords = [w for w in words if w and w not in stop and len(w) > 2]
    if not keywords:
        return question
    # FTS5 OR query
    return " OR ".join(keywords)
