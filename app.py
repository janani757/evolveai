
import os
import re
import json
import base64
import socket
import ipaddress
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

import requests
import pymupdf as fitz
import google.generativeai as genai

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from playwright.sync_api import sync_playwright


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

DATABASE_PATH = BASE_DIR / "evolveai.db"

MAX_PDF_SIZE = 20 * 1024 * 1024
MAX_PDF_TEXT = 50000
MAX_PDF_PAGES = 10
MAX_WEB_RESULTS = 5
MAX_SOURCE_TEXT = 10000
MAX_SCREENSHOTS = 3


# =========================================================
# 2. FASTAPI
# =========================================================

app = FastAPI(
    title="EvolveAI",
    description="AI Research and Debate Assistant",
    version="3.0.0"
)

# CORS CONFIGURATION
# Allow the deployed Vercel frontend and local development.

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://evolveai-7g2i.vercel.app",
        "http://localhost:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =========================================================
# 3. DATABASE
# =========================================================

def get_db():
    connection = sqlite3.connect(str(DATABASE_PATH))
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    with get_db() as db:

        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                rating INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS improvements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                previous_answer TEXT NOT NULL,
                feedback TEXT NOT NULL,
                improved_answer TEXT NOT NULL,
                changes_made TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


init_database()


# =========================================================
# 4. REQUEST MODELS
# =========================================================

class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class RegisterRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=200)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5000)
    username: str = Field(min_length=1, max_length=80)
    conversation_id: str = ""
    pdf_text: str = ""
    debate: bool = True
    deep_research: bool = False
    verify_facts: bool = True


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int


class ImproveRequest(BaseModel):
    question: str
    previous_answer: str
    feedback: str


# =========================================================
# 5. BASIC ENDPOINTS
# =========================================================

@app.get("/")
def home():
    return {
        "app": "EvolveAI",
        "status": "running",
        "version": "3.0.0"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "gemini_configured": bool(GEMINI_API_KEY),
        "tavily_configured": bool(TAVILY_API_KEY),
        "model": GEMINI_MODEL
    }


# =========================================================
# 6. DEMO LOGIN AND REGISTER
# =========================================================

@app.post("/api/register")
def register(request: RegisterRequest):
    username = request.username.strip()

    if not username:
        raise HTTPException(400, "Username is required.")

    return {
        "success": True,
        "username": username,
        "message": "Demo registration successful."
    }


@app.post("/api/login")
def login(request: LoginRequest):
    username = request.username.strip()

    if not username:
        raise HTTPException(400, "Username is required.")

    return {
        "success": True,
        "username": username,
        "message": "Demo login successful."
    }


# =========================================================
# 7. CONVERSATION HISTORY
# =========================================================

@app.get("/api/conversations/{username}")
def get_conversations(username: str):

    with get_db() as db:
        rows = db.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE username = ?
            ORDER BY updated_at DESC
        """, (username,)).fetchall()

    return {"items": [dict(row) for row in rows]}


@app.get("/api/conversation/{conversation_id}")
def get_conversation(conversation_id: str, username: str):

    with get_db() as db:

        conversation = db.execute("""
            SELECT * FROM conversations
            WHERE id = ? AND username = ?
        """, (conversation_id, username)).fetchone()

        if not conversation:
            raise HTTPException(404, "Conversation not found.")

        messages = db.execute("""
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id
        """, (conversation_id,)).fetchall()

    return {
        "conversation": dict(conversation),
        "messages": [dict(row) for row in messages]
    }


@app.delete("/api/conversation/{conversation_id}")
def delete_conversation(conversation_id: str, username: str):

    with get_db() as db:

        db.execute("""
            DELETE FROM messages
            WHERE conversation_id = ?
        """, (conversation_id,))

        result = db.execute("""
            DELETE FROM conversations
            WHERE id = ? AND username = ?
        """, (conversation_id, username))

        if result.rowcount == 0:
            raise HTTPException(404, "Conversation not found.")

    return {"success": True}


def save_message(conversation_id, role, content):
    with get_db() as db:
        db.execute("""
            INSERT INTO messages
            (conversation_id, role, content)
            VALUES (?, ?, ?)
        """, (conversation_id, role, content))

        db.execute("""
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (conversation_id,))


# =========================================================
# 8. GEMINI
# =========================================================

def gemini_generate(prompt, temperature=0.2, max_tokens=3000):

    if not GEMINI_API_KEY:
        raise HTTPException(
            503,
            "GEMINI_API_KEY is missing in .env"
        )

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)

        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens
            }
        )

        answer = getattr(response, "text", None)

        if not answer:
            raise ValueError("Gemini returned an empty response.")

        return answer.strip()

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            502,
            f"Gemini error: {str(error)}"
        )


def extract_json(raw):
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start >= 0 and end > start:
            return json.loads(cleaned[start:end + 1])

    raise ValueError("Invalid JSON response from AI.")


# =========================================================
# 9. URL SAFETY
# =========================================================

def is_safe_public_url(url):

    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https"):
            return False

        hostname = parsed.hostname

        if not hostname:
            return False

        if hostname.lower() in ("localhost", "localhost.localdomain"):
            return False

        addresses = socket.getaddrinfo(
            hostname,
            None,
            type=socket.SOCK_STREAM
        )

        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])

            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
            ):
                return False

        return True

    except Exception:
        return False


# =========================================================
# 10. TAVILY WEB SEARCH
# =========================================================

def search_web(query):

    if not TAVILY_API_KEY:
        raise HTTPException(
            503,
            "TAVILY_API_KEY is missing in .env"
        )

    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": TAVILY_API_KEY,
                "query": query,
                "search_depth": "advanced",
                "max_results": MAX_WEB_RESULTS,
                "include_answer": False,
                "include_raw_content": True
            },
            timeout=45
        )

        response.raise_for_status()
        data = response.json()

        results = []

        for item in data.get("results", []):

            url = item.get("url", "").strip()

            if not url:
                continue

            results.append({
                "title": item.get("title") or "Untitled source",
                "url": url,
                "snippet": item.get("content") or "",
                "raw_content": item.get("raw_content") or ""
            })

        return results

    except requests.RequestException as error:
        raise HTTPException(
            502,
            f"Web search failed: {str(error)}"
        )


def perform_research_search(question, deep_research):

    queries = [question]

    if deep_research:
        queries.extend([
            question + " latest developments recent evidence",
            question + " limitations criticism counterarguments"
        ])

    combined = []
    seen = set()

    for query in queries:

        for result in search_web(query):

            if result["url"] not in seen:
                seen.add(result["url"])
                combined.append(result)

    return combined[:MAX_WEB_RESULTS * (3 if deep_research else 1)]


# =========================================================
# 11. WEBSITE CONTENT EXTRACTION
# =========================================================

def extract_website_text(url):

    if not is_safe_public_url(url):
        return ""

    try:
        response = requests.get(
            url,
            timeout=18,
            headers={
                "User-Agent": "Mozilla/5.0 EvolveAI Research Assistant"
            },
            allow_redirects=False,
            stream=True
        )

        if response.status_code >= 300:
            return ""

        content_type = response.headers.get("content-type", "")

        if "text/html" not in content_type.lower():
            return ""

        raw = response.raw.read(
            MAX_SOURCE_TEXT * 5,
            decode_content=True
        )

        html = raw.decode(
            response.encoding or "utf-8",
            errors="replace"
        )

        soup = BeautifulSoup(html, "html.parser")

        for element in soup([
            "script", "style", "nav", "footer",
            "header", "noscript", "svg", "form"
        ]):
            element.decompose()

        title = (
            soup.title.get_text(" ", strip=True)
            if soup.title else ""
        )

        text = soup.get_text(separator=" ", strip=True)

        return (title + "\n" + text)[:MAX_SOURCE_TEXT]

    except Exception as error:
        print("Website extraction error:", error)
        return ""


def prepare_sources(search_results):

    sources = []

    for index, result in enumerate(search_results, start=1):

        extracted = extract_website_text(result["url"])

        if extracted:
            content = extracted
            status = "FULL_PAGE_READ"

        elif result.get("raw_content"):
            content = result["raw_content"][:MAX_SOURCE_TEXT]
            status = "TAVILY_RAW_CONTENT_ONLY"

        else:
            content = result["snippet"]
            status = "SEARCH_SNIPPET_ONLY"

        sources.append({
            "id": f"S{index}",
            "title": result["title"],
            "url": result["url"],
            "snippet": result["snippet"],
            "content": content,
            "read_status": status,
            "screenshot": None
        })

    return sources


# =========================================================
# 12. PDF RAG
# =========================================================

def chunk_pdf_text(pdf_text, chunk_size=1200, overlap=200):

    if not pdf_text.strip():
        return []

    chunks = []

    sections = re.split(r"(?=PAGE\s+\d+)", pdf_text)

    for section in sections:

        section = section.strip()

        if not section:
            continue

        match = re.search(r"PAGE\s+(\d+)", section)

        page_number = int(match.group(1)) if match else None

        content = re.sub(
            r"^PAGE\s+\d+",
            "",
            section
        ).strip()

        start = 0

        while start < len(content):

            end = start + chunk_size
            part = content[start:end].strip()

            if part:
                chunks.append({
                    "page": page_number,
                    "text": part
                })

            if end >= len(content):
                break

            start = end - overlap

    return chunks


def retrieve_relevant_chunks(question, chunks, top_k=5):

    stop_words = {
        "what", "when", "where", "which", "with",
        "from", "that", "this", "have", "about",
        "explain", "into", "does", "are", "the",
        "and", "for", "how", "why"
    }

    words = set(
        re.findall(r"[a-zA-Z0-9]{3,}", question.lower())
    ) - stop_words

    ranked = []

    for chunk in chunks:

        text = chunk["text"].lower()

        score = sum(1 for word in words if word in text)

        if score:
            ranked.append((score, chunk))

    ranked.sort(key=lambda item: item[0], reverse=True)

    return [item[1] for item in ranked[:top_k]]


# =========================================================
# 13. RESEARCH ANSWER
# =========================================================

def generate_research_answer(question, sources, pdf_chunks, debate=True):

    source_information = ""

    for source in sources:
        source_information += f"""
[{source["id"]}]
Title: {source["title"]}
URL: {source["url"]}
Reading status: {source["read_status"]}
Content:
{source["content"][:9000]}
"""

    relevant_pdf = retrieve_relevant_chunks(
        question,
        pdf_chunks,
        top_k=5
    )

    pdf_information = ""

    for index, chunk in enumerate(relevant_pdf, start=1):
        pdf_information += f"""
[PDF EVIDENCE {index}]
Page: {chunk["page"]}
Text: {chunk["text"]}
"""

    debate_instruction = ""

    if debate:
        debate_instruction = """
DEBATE MODE:
- Challenge unsupported assumptions politely.
- Explain relevant counterarguments.
- Do not agree just to please the user.
- Support disagreements with evidence.
"""

    prompt = f"""
You are EvolveAI, an evidence-oriented research assistant.

USER QUESTION:
{question}

WEB SOURCE MATERIAL:
{source_information}

UPLOADED PDF EVIDENCE:
{pdf_information}

RULES:
1. Read the supplied material before answering.
2. Do not invent facts, statistics, dates or events.
3. Use [S1], [S2] for web citations.
4. Use [PDF page X] for PDF evidence.
5. Cite only when supplied content supports the claim.
6. Do not claim a snippet is a fully read page.
7. If evidence is missing, say it could not be verified.
8. Separate facts from analysis and predictions.
9. Mention disagreements between sources.
10. Never invent citations.

{debate_instruction}

Use these sections:

## Answer
## Evidence and Sources
## Limitations and Uncertainties
## Conclusion
"""

    return gemini_generate(
        prompt,
        temperature=0.2,
        max_tokens=3500
    )


# =========================================================
# 14. FACT VERIFICATION
# =========================================================

def extract_claims(answer):

    prompt = f"""
Extract individual checkable factual claims from this answer.
Do not verify them or add new claims.
Ignore headings and opinions.

ANSWER:
{answer}

Return valid JSON only:
{{
  "claims": [
    {{"claim": "One factual claim"}}
  ]
}}

Maximum 15 claims.
"""

    try:
        raw = gemini_generate(
            prompt,
            temperature=0,
            max_tokens=2000
        )

        data = extract_json(raw)

        return [
            item["claim"].strip()
            for item in data.get("claims", [])
            if isinstance(item, dict) and item.get("claim")
        ][:15]

    except Exception as error:
        print("Claim extraction error:", error)
        return []


def verify_claim(claim, sources, pdf_chunks):

    evidence_items = []

    for source in sources:

        if source.get("content", "").strip():
            evidence_items.append({
                "id": source["id"],
                "title": source["title"],
                "url": source["url"],
                "text": source["content"][:7000]
            })

    for index, chunk in enumerate(pdf_chunks):

        evidence_items.append({
            "id": f"PDF{index + 1}",
            "title": "Uploaded PDF",
            "url": "",
            "page": chunk.get("page"),
            "text": chunk["text"][:2000]
        })

    if not evidence_items:
        return {
            "claim": claim,
            "status": "UNVERIFIED",
            "explanation": "No usable evidence was available.",
            "evidence": []
        }

    evidence_text = ""

    for item in evidence_items:
        evidence_text += f"""
Evidence ID: {item["id"]}
Title: {item["title"]}
URL: {item["url"]}
Page: {item.get("page", "N/A")}
TEXT:
{item["text"]}
"""

    prompt = f"""
You are an independent claim verification system.

CLAIM:
{claim}

AVAILABLE EVIDENCE:
{evidence_text}

RULES:
1. Use only supplied evidence.
2. Do not use general knowledge as proof.
3. Do not invent quotations.
4. Mark contradicted only if evidence directly disagrees.
5. Mark partially supported if only part is supported.
6. Mark unverified if adequate evidence is missing.
7. Quote exact words from evidence.

Return valid JSON:
{{
  "status": "SUPPORTED",
  "explanation": "Short explanation",
  "evidence": [
    {{
      "source_id": "S1",
      "quote": "Exact quotation",
      "page": null
    }}
  ]
}}

Allowed statuses:
SUPPORTED
PARTIALLY_SUPPORTED
CONTRADICTED
UNVERIFIED
"""

    try:
        raw = gemini_generate(
            prompt,
            temperature=0,
            max_tokens=1200
        )

        data = extract_json(raw)

        allowed = {
            "SUPPORTED",
            "PARTIALLY_SUPPORTED",
            "CONTRADICTED",
            "UNVERIFIED"
        }

        status = str(data.get("status", "UNVERIFIED")).upper()

        if status not in allowed:
            status = "UNVERIFIED"

        verified = []

        for item in data.get("evidence", []):

            source_id = item.get("source_id", "")
            quote = str(item.get("quote", "")).strip()

            matched = next(
                (x for x in evidence_items if x["id"] == source_id),
                None
            )

            if not matched or not quote:
                continue

            if quote.lower() not in matched["text"].lower():
                continue

            verified.append({
                "source_id": source_id,
                "title": matched["title"],
                "url": matched["url"],
                "quote": quote,
                "page": item.get("page") or matched.get("page")
            })

        if status in ("SUPPORTED", "PARTIALLY_SUPPORTED") and not verified:
            status = "UNVERIFIED"

        return {
            "claim": claim,
            "status": status,
            "explanation": data.get("explanation", ""),
            "evidence": verified
        }

    except Exception as error:
        print("Verification error:", error)

        return {
            "claim": claim,
            "status": "UNVERIFIED",
            "explanation": "Independent verification could not be completed.",
            "evidence": []
        }


def verify_all_claims(answer, sources, pdf_chunks):

    claims = extract_claims(answer)
    results = []

    for claim in claims:
        results.append(
            verify_claim(claim, sources, pdf_chunks)
        )

    counts = {
        "SUPPORTED": 0,
        "PARTIALLY_SUPPORTED": 0,
        "CONTRADICTED": 0,
        "UNVERIFIED": 0
    }

    for item in results:
        counts[item["status"]] += 1

    return {
        "claims": results,
        "summary": counts,
        "total_claims": len(results)
    }


# =========================================================
# 15. WEBSITE SCREENSHOTS
# =========================================================

def capture_website_screenshot(url):

    if not is_safe_public_url(url):
        return None

    try:
        with sync_playwright() as playwright:

            browser = playwright.chromium.launch(headless=True)

            page = browser.new_page(
                viewport={"width": 1280, "height": 800}
            )

            def safe_route(route):
                if is_safe_public_url(route.request.url):
                    route.continue_()
                else:
                    route.abort()

            page.route("**/*", safe_route)

            page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=15000
            )

            image = page.screenshot(
                type="jpeg",
                quality=60,
                full_page=False
            )

            browser.close()

            encoded = base64.b64encode(image).decode("utf-8")

            return "data:image/jpeg;base64," + encoded

    except Exception as error:
        print("Screenshot error:", error)
        return None


# =========================================================
# 16. MAIN CHAT API
# =========================================================

@app.post("/api/chat")
def chat(request: ChatRequest):

    question = request.query.strip()
    username = request.username.strip()

    if not question:
        raise HTTPException(400, "Please enter a question.")

    conversation_id = request.conversation_id.strip()

    with get_db() as db:

        if conversation_id:

            existing = db.execute("""
                SELECT id FROM conversations
                WHERE id = ? AND username = ?
            """, (conversation_id, username)).fetchone()

            if not existing:
                raise HTTPException(404, "Conversation not found.")

        else:

            import uuid

            conversation_id = str(uuid.uuid4())

            db.execute("""
                INSERT INTO conversations (id, username, title)
                VALUES (?, ?, ?)
            """, (
                conversation_id,
                username,
                question[:65]
            ))

    save_message(conversation_id, "user", question)

    try:

        search_results = perform_research_search(
            question,
            request.deep_research
        )

        sources = prepare_sources(search_results)

        pdf_chunks = chunk_pdf_text(
            request.pdf_text[:MAX_PDF_TEXT]
        )

        relevant_pdf = retrieve_relevant_chunks(
            question,
            pdf_chunks,
            top_k=5
        )

        answer = generate_research_answer(
            question,
            sources,
            pdf_chunks,
            request.debate
        )

        if request.verify_facts:
            verification = verify_all_claims(
                answer,
                sources,
                relevant_pdf
            )
        else:
            verification = {
                "claims": [],
                "summary": {
                    "SUPPORTED": 0,
                    "PARTIALLY_SUPPORTED": 0,
                    "CONTRADICTED": 0,
                    "UNVERIFIED": 0
                },
                "total_claims": 0
            }

        for source in sources[:MAX_SCREENSHOTS]:
            source["screenshot"] = capture_website_screenshot(
                source["url"]
            )

        public_sources = []

        for source in sources:
            public_sources.append({
                "id": source["id"],
                "title": source["title"],
                "url": source["url"],
                "snippet": source["snippet"],
                "read_status": source["read_status"],
                "screenshot": (
                    {
                        "title": source["title"],
                        "image": source["screenshot"]
                    }
                    if source["screenshot"] else None
                )
            })

        pdf_results = [
            {
                "page": chunk["page"],
                "text": chunk["text"]
            }
            for chunk in relevant_pdf
        ]

        save_message(conversation_id, "assistant", answer)

        return {
            "conversation_id": conversation_id,
            "answer": answer,
            "sources": public_sources,
            "verification": verification,
            "pdf_evidence": pdf_results,
            "evidence_count": len(public_sources),
            "note": (
                "Verification checks claims against retrieved evidence. "
                "It does not guarantee absolute truth."
            )
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            500,
            f"Research failed: {str(error)}"
        )


# =========================================================
# 17. PDF UPLOAD
# =========================================================

@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):

    filename = file.filename or "uploaded.pdf"

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    pdf_bytes = await file.read()

    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise HTTPException(413, "PDF must not exceed 20 MB.")

    if not pdf_bytes.startswith(b"%PDF"):
        raise HTTPException(400, "Invalid PDF file.")

    try:

        document = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        if document.page_count == 0:
            raise HTTPException(400, "PDF contains no pages.")

        extracted = []
        screenshots = []

        for page_index in range(document.page_count):

            page = document.load_page(page_index)

            page_text = page.get_text("text")

            if page_text.strip():
                extracted.append(
                    f"\nPAGE {page_index + 1}\n{page_text}"
                )

            if page_index < MAX_PDF_PAGES:

                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(1.2, 1.2),
                    alpha=False
                )

                encoded = base64.b64encode(
                    pixmap.tobytes("jpeg")
                ).decode("utf-8")

                screenshots.append({
                    "page": page_index + 1,
                    "image": "data:image/jpeg;base64," + encoded
                })

        page_count = document.page_count
        document.close()

        pdf_text = "\n".join(extracted)

        warning = ""

        if not pdf_text.strip():
            warning = (
                "No selectable text found. Scanned PDF OCR "
                "is not implemented in this version."
            )

        return {
            "filename": filename,
            "pages": page_count,
            "text": pdf_text[:MAX_PDF_TEXT],
            "screenshots": screenshots,
            "warning": warning
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            400,
            f"PDF processing failed: {str(error)}"
        )


# =========================================================
# 18. FEEDBACK
# =========================================================

@app.post("/api/feedback")
def save_feedback(request: FeedbackRequest):

    if request.rating not in (1, -1):
        raise HTTPException(400, "Rating must be 1 or -1.")

    with get_db() as db:
        db.execute("""
            INSERT INTO feedback (question, answer, rating)
            VALUES (?, ?, ?)
        """, (
            request.question,
            request.answer,
            request.rating
        ))

    return {
        "saved": True,
        "message": "Feedback recorded."
    }


@app.get("/api/metrics")
def get_metrics():

    with get_db() as db:

        total = db.execute(
            "SELECT COUNT(*) FROM feedback"
        ).fetchone()[0]

        positive = db.execute(
            "SELECT COUNT(*) FROM feedback WHERE rating = 1"
        ).fetchone()[0]

        negative = db.execute(
            "SELECT COUNT(*) FROM feedback WHERE rating = -1"
        ).fetchone()[0]

    return {
        "total_feedback": total,
        "positive_feedback": positive,
        "negative_feedback": negative
    }


# =========================================================
# 19. ANSWER IMPROVEMENT
# =========================================================

@app.post("/api/improve")
def improve_answer(request: ImproveRequest):

    prompt = f"""
You are EvolveAI's answer improvement engine.

ORIGINAL QUESTION:
{request.question}

PREVIOUS ANSWER:
{request.previous_answer}

USER FEEDBACK:
{request.feedback}

TASK:
Produce a genuinely improved complete answer.

RULES:
1. Preserve accurate useful content.
2. Correct errors and clarify confusing statements.
3. Never invent facts, statistics, URLs or citations.
4. Do not claim newly fact-checked information.
5. Return a complete standalone answer.
6. List specific changes.

Return valid JSON:
{{
  "improved_answer": "Complete revised answer",
  "changes_made": ["Change one", "Change two"]
}}
"""

    try:

        raw = gemini_generate(
            prompt,
            temperature=0.2,
            max_tokens=3500
        )

        data = extract_json(raw)

        improved = str(
            data.get("improved_answer", "")
        ).strip()

        changes = data.get("changes_made", [])

        if not improved:
            raise ValueError("Empty improved answer.")

        if not isinstance(changes, list):
            changes = []

        changes = [
            str(item).strip()
            for item in changes
            if str(item).strip()
        ][:12]

        with get_db() as db:

            db.execute("""
                INSERT INTO feedback (question, answer, rating)
                VALUES (?, ?, -1)
            """, (
                request.question,
                request.previous_answer
            ))

            db.execute("""
                INSERT INTO improvements
                (question, previous_answer, feedback,
                 improved_answer, changes_made)
                VALUES (?, ?, ?, ?, ?)
            """, (
                request.question,
                request.previous_answer,
                request.feedback,
                improved,
                json.dumps(changes, ensure_ascii=False)
            ))

        return {
            "success": True,
            "previous_answer": request.previous_answer,
            "improved_answer": improved,
            "feedback": request.feedback,
            "changes_made": changes
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            502,
            f"Answer improvement failed: {str(error)}"
        )


# =========================================================
# 20. IMPROVEMENT HISTORY
# =========================================================

@app.get("/api/improvements")
def get_improvement_history():

    with get_db() as db:
        rows = db.execute("""
            SELECT id, question, previous_answer, feedback,
                   improved_answer, changes_made, created_at
            FROM improvements
            ORDER BY id DESC
            LIMIT 50
        """).fetchall()

    items = []

    for row in rows:

        item = dict(row)

        try:
            item["changes_made"] = json.loads(
                item["changes_made"]
            )
        except Exception:
            item["changes_made"] = []

        items.append(item)

    return {
        "items": items,
        "total": len(items)
    }
