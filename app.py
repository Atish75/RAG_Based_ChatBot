import os
import re
import time
import chromadb
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
# from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError

# 1. Setup Gemini & Local Embedding Model
load_dotenv()
client = genai.Client()
# embed_model = SentenceTransformer("all-MiniLM-L6-v2")
USE_LOCAL = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"

if USE_LOCAL:
    from sentence_transformers import SentenceTransformer
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    def get_embeddings(texts: List[str]) -> List[List[float]]:
        return embed_model.encode(texts).tolist()
else:
    def get_embeddings(texts: List[str]) -> List[List[float]]:
        res = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts
        )
        return [e.values for e in res.embeddings]
PDF_FOLDER = "./pdfs"
os.makedirs(PDF_FOLDER, exist_ok=True)

# 2. Load Existing ChromaDB
chroma_client = chromadb.PersistentClient(path=r"./chroma_db")
collection = chroma_client.get_or_create_collection(name="multi_pdf_notes")

all_ids = []
all_docs = []
all_metas = []
bm25_index = None
doc_map = {}
available_files = []

def tokenize(text: str):
    return text.lower().split()

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(text: str, size: int = 350, overlap: int = 50):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

def reload_index():
    global all_ids, all_docs, all_metas, bm25_index, doc_map, available_files
    all_data = collection.get(include=["documents", "metadatas"])
    all_ids = all_data["ids"]
    all_docs = all_data["documents"]
    all_metas = all_data["metadatas"]
    bm25_index = BM25Okapi([tokenize(doc) for doc in all_docs]) if all_docs else None
    doc_map = {
        doc_id: {"doc": doc, "meta": meta}
        for doc_id, doc, meta in zip(all_ids, all_docs, all_metas)
    }
    available_files = sorted({m["source"] for m in all_metas if m and "source" in m})

# Initial load at server start
reload_index()

# 3. FastAPI App Setup
app = FastAPI(title="Hybrid RAG Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory session history
chat_history: List[dict] = []

class AskRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None

def format_history(history, max_turns=4):
    recent = history[-(max_turns * 2):]
    return "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['text']}"
        for m in recent
    )

def rewrite_query(user_query, history):
    if not history:
        return user_query
    history_text = format_history(history, max_turns=3)
    prompt = f"""
Rewrite the user's latest question as a clear, self-contained English 
search query based on the chat history provided below. 
Output only the final rewritten query, without any explanation.

CHAT HISTORY:
{history_text}

NEW QUESTION: {user_query}
REWRITTEN QUERY:"""
    for _ in range(3):
        try:
            res = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0)
            )
            rewritten = res.text.strip().strip('"')
            return rewritten if rewritten else user_query
        except ServerError:
            time.sleep(2)
    return user_query

def hybrid_search(query, selected_source=None, top_k=4, k_rrf=60):
    if not all_docs or bm25_index is None:
        return []

    query_embedding = get_embeddings([query])
    query_kwargs = {
        "query_embeddings": query_embedding,
        "n_results": min(10, len(all_docs))
    }
    if selected_source:
        query_kwargs["where"] = {"source": selected_source}

    vector_results = collection.query(**query_kwargs)
    vector_ids = vector_results["ids"][0] if vector_results["ids"] else []

    bm25_scores = bm25_index.get_scores(tokenize(query))
    bm25_candidates = []
    for idx, score in enumerate(bm25_scores):
        if selected_source and all_metas[idx].get("source") != selected_source:
            continue
        if score > 0:
            bm25_candidates.append((all_ids[idx], score))
    bm25_candidates.sort(key=lambda x: x[1], reverse=True)
    bm25_ids = [item[0] for item in bm25_candidates[:10]]

    rrf_scores = {}
    for rank, doc_id in enumerate(vector_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

    return [
        {
            "source": doc_map[doc_id]["meta"]["source"],
            "page": doc_map[doc_id]["meta"]["page"],
            "doc": doc_map[doc_id]["doc"],
            "rrf_score": round(rrf_scores[doc_id], 4),
            "found_by": "+".join(
                (["Vector"] if doc_id in vector_ids else []) +
                (["BM25"] if doc_id in bm25_ids else [])
            )
        }
        for doc_id in sorted_ids
    ]

# --- Routes ---
@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.get("/files")
def get_files():
    return {"files": available_files}

@app.post("/clear")
def clear_memory():
    chat_history.clear()
    return {"status": "cleared"}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        return {"status": "error", "message": "Only .pdf files are allowed!"}

    if file.filename in available_files:
        return {"status": "error", "message": f"'{file.filename}' Already indexed."}

    filepath = os.path.join(PDF_FOLDER, file.filename)
    content = await file.read()
    with open(filepath, "wb") as f:
        f.write(content)

    reader = PdfReader(filepath)
    ids, docs, metas = [], [], []
    chunk_counter = 0

    for page_num, page in enumerate(reader.pages, start=1):
        cleaned = clean_text(page.extract_text() or "")
        if not cleaned:
            continue
        for chunk in chunk_text(cleaned):
            ids.append(f"{file.filename}_p{page_num}_c{chunk_counter}")
            docs.append(chunk)
            metas.append({"source": file.filename, "page": page_num})
            chunk_counter += 1

    if not docs:
        return {"status": "error", "message": "No text is extracted form this PDF."}

    embeddings = get_embeddings(docs)
    collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)

    # Refresh BM25 + dropdown list immediately
    reload_index()

    return {
        "status": "success",
        "message": f"'{file.filename}' indexed! ({len(docs)} chunks added)",
        "files": available_files
    }

@app.post("/ask")
def ask_rag(req: AskRequest):
    source = req.source_filter if req.source_filter and req.source_filter != "ALL" else None
    rewritten = rewrite_query(req.query, chat_history)
    retrieved = hybrid_search(rewritten, selected_source=source)

    if not retrieved:
        return {
            "answer": "According to this filter nothing matches from documents.",
            "rewritten_query": rewritten if rewritten != req.query else None,
            "sources": []
        }

    combined_context = "\n\n---\n\n".join(
        f"[File: {item['source']} | Page {item['page']}]\n{item['doc']}"
        for item in retrieved
    )
    history_text = format_history(chat_history, max_turns=4)

    system_rules = f"""
You are a strict document assistant. Answer ONLY from the CONTEXT below.
Rules:
1. Language matching (CRITICAL): Always reply in the EXACT same language as the user's question.
   - If the user asks in English, reply strictly in English.
   - If the user asks in Hindi or Hinglish (Roman Hindi), reply in Hindi/Hinglish.
2. End your answer with the file name and page number, e.g., (File: rent_ride.pdf, Page 1).
3. If the answer is not in the CONTEXT, reply in the user's language saying you couldn't find it in the selected document.
4. Use RECENT CONVERSATION only to understand follow-up context, but take facts strictly from CONTEXT.

RECENT CONVERSATION:
{history_text if history_text else "None"}

CONTEXT:
\"\"\"
{combined_context}
\"\"\"
"""
    answer_text = "Server abhi busy hai, thodi der baad try karo."
    for _ in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=req.query,
                config=types.GenerateContentConfig(
                    system_instruction=system_rules,
                    temperature=0.1,
                )
            )
            answer_text = response.text
            chat_history.append({"role": "user", "text": req.query})
            chat_history.append({"role": "assistant", "text": answer_text})
            break
        except ServerError:
            time.sleep(2)

    return {
        "answer": answer_text,
        "rewritten_query": rewritten if rewritten != req.query else None,
        "sources": [
            {
                "source": r["source"],
                "page": r["page"],
                "rrf_score": r["rrf_score"],
                "found_by": r["found_by"]
            }
            for r in retrieved
        ]
    }