# Hybrid RAG Chatbot (FastAPI + ChromaDB + BM25 + RRF)

A lightweight, **Hybrid Retrieval-Augmented Generation (RAG)** web chatbot built with **FastAPI**, **ChromaDB**, **BM25**, and **Google Gemini API**. Upload PDFs directly from a clean, mobile-responsive light-mode interface, filter searches by specific documents, ask questions by **typing or speaking**, and hear AI responses read aloud automatically.

# Live Link : https://rag-based-chatbot-p2rh.onrender.com

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?style=for-the-badge&logo=render&logoColor=white)](https://rag-based-chatbot-p2rh.onrender.com)

[![Listed on Agensi.io](https://img.shields.io/badge/Listed%20on-Agensi.io%20(Free)-6366F1?style=for-the-badge)](https://www.agensi.io/skills/hybrid-rag-workflow)
## Key Features

- **Hybrid Search (Vector + Keyword):** Combines semantic similarity search via **ChromaDB** with keyword matching via **BM25Okapi**.
- **Reciprocal Rank Fusion (RRF):** Merges and re-ranks results from both Vector and BM25 retrievers for higher accuracy.
- **Dual Embedding Mode (Local & Cloud):**
  - **Local Mode (`USE_LOCAL_EMBEDDINGS=true`):** Runs `all-MiniLM-L6-v2` offline with zero embedding API calls.
  - **Cloud Mode (Default / Render):** Uses `gemini-embedding-001` API so the app runs smoothly within Render's 512 MB RAM free tier.
- **Conversation Memory & Silent Query Rewriting:** Maintains short-term chat history and rewrites follow-up questions behind the scenes into standalone search queries (kept hidden from the chat UI for a cleaner experience).
- **Strict Language Matching:** Automatically responds in **English** when asked in English, and in **Hindi/Hinglish** when asked in Hindi/Hinglish.
- **Voice Input (Speech-to-Text):** Built-in microphone button (`🎤`) powered by the browser's **Web Speech API**—speak your question and it automatically transcribes into the input box.
- **Auto-Speak Voice Output (Text-to-Speech):** Automatically reads every AI reply aloud as soon as it finishes generating, with **Voice Selector**, **🔊 Listen**, and **⏹ Stop** controls.
- **Live PDF Upload & Indexing:** Upload new `.pdf` files straight from the UI—automatically chunks, embeds, saves to ChromaDB, and refreshes the BM25 index without restarting the server.
- **Source Filtering & Citations:** Filter queries across `All PDFs` or a single selected document, with source file name, page number, retriever (`Vector+BM25`), and RRF score badges shown under each reply.
- **Mobile-Responsive UI:** Clean light-mode layout using `100dvh`, a 2×2 mobile header grid, proper word wrapping, and zoom-safe inputs for smooth usage on both desktop and phones.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **LLM & Cloud Embeddings:** Google Gemini (`google-genai` / `gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Local Embeddings & Vector DB:** `sentence-transformers` (`all-MiniLM-L6-v2`, optional local mode), ChromaDB
- **Keyword Search & Ranking:** `rank-bm25`, Reciprocal Rank Fusion (RRF)
- **PDF Processing:** `pypdf`
- **Frontend:** HTML, CSS, Vanilla JavaScript, Web Speech API (TTS & STT)

