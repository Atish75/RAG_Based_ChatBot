import os
import re
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF_FOLDER = "./pdfs"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "multi_pdf_notes"
CHUNK_SIZE = 350
CHUNK_OVERLAP = 50

# 1. Folders ensure karo
os.makedirs(PDF_FOLDER, exist_ok=True)

# 2. ChromaDB & Embedding Model load karo
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Already indexed files check karo (duplicates bachane ke liye)
existing = collection.get(include=["metadatas"])
indexed_files = {m["source"] for m in existing["metadatas"] if m and "source" in m}

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

# 3. Saari PDFs scan aur index karo
pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]

if not pdf_files:
    print(f"'{PDF_FOLDER}' folder khali hai! Pehle kuch PDF files daalo.")
    exit()

new_added = 0
for filename in pdf_files:
    if filename in indexed_files:
        print(f" [SKIP] Already indexed: {filename}")
        continue

    filepath = os.path.join(PDF_FOLDER, filename)
    print(f" [INDEXING] {filename} ...")
    reader = PdfReader(filepath)

    ids, docs, metas = [], [], []
    chunk_counter = 0

    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = clean_text(raw)
        if not cleaned:
            continue

        for chunk in chunk_text(cleaned):
            chunk_id = f"{filename}_p{page_num}_c{chunk_counter}"
            ids.append(chunk_id)
            docs.append(chunk)
            metas.append({"source": filename, "page": page_num})
            chunk_counter += 1

    if docs:
        embeddings = embed_model.encode(docs).tolist()
        collection.add(
            ids=ids,
            documents=docs,
            embeddings=embeddings,
            metadatas=metas,
        )
        print(f"   -> Done! {len(docs)} chunks added from {filename}")
        new_added += 1
    else:
        print(f"   -> Warning: {filename} se koi text extract nahi hua.")

print(f"\nComplete! Total new PDFs indexed: {new_added}")