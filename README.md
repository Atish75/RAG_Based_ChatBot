# Hybrid RAG Chatbot (FastAPI + ChromaDB + BM25 + RRF)

A lightweight, local-first **Hybrid Retrieval-Augmented Generation (RAG)** web chatbot built with **FastAPI**, **ChromaDB**, **BM25**, and **Google Gemini API**. It allows you to upload PDFs directly from a clean light-mode web interface, filter searches by specific documents, ask context-aware follow-up questions, and listen to AI responses using browser-based Text-to-Speech.

## Key Features

- **Hybrid Search (Vector + Keyword):** Combines semantic similarity search via **ChromaDB** (`all-MiniLM-L6-v2` embeddings) with keyword matching via **BM25Okapi**.
- **Reciprocal Rank Fusion (RRF):** Merges and re-ranks results from both Vector and BM25 retrievers for higher accuracy.
- **Conversation Memory & Query Rewriting:** Maintains short-term chat history and rewrites follow-up questions into standalone search queries before retrieval.
- **Strict Language Matching:** Automatically responds in **English** when asked in English, and in **Hindi/Hinglish** when asked in Hindi/Hinglish.
- **Live PDF Upload & Indexing:** Upload new `.pdf` files straight from the UI—automatically chunks, embeds, saves to ChromaDB, and refreshes the BM25 index without restarting the server.
- **Source Filtering & Citations:** Filter queries across all PDFs or a single selected document, with source file name, page number, retriever (`Vector+BM25`), and RRF score badges shown under each reply.
- **Built-in Voice Output (TTS):** Zero-setup Text-to-Speech using the browser's **Web Speech API** with Play, Stop, and Voice selection controls.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **LLM:** Google Gemini (`google-genai` / `gemini-3.5-flash-lite`)
- **Embeddings & Vector DB:** `sentence-transformers` (`all-MiniLM-L6-v2`), ChromaDB
- **Keyword Search & Ranking:** `rank-bm25`, Reciprocal Rank Fusion (RRF)
- **PDF Processing:** `pypdf`
- **Frontend:** HTML, CSS, Vanilla JavaScript, Web Speech API