# Mahabharata Chat

A simple chat UI over a bundled Mahabharata corpus. At server startup, the app loads four Ganguli translation volumes and builds an in-memory BM25 keyword index. Each question retrieves matching passages, then Groq generates an answer with citations. There is no upload step, local embedding model, or separate embeddings API.

## Requirements

- Node.js 20 or newer
- A newly created Groq API key

## Run locally

```powershell
Copy-Item .env.example .env
```

Put your new key in `.env` as `GROQ_API_KEY=...`. Do not commit `.env`. Then run:

```powershell
node server.mjs
```

Open http://127.0.0.1:8000. The built-in source index is ready when the page loads; the Groq key is used only when you send a message. The included corpus and source details are in `data/sources/`.

## How retrieval works

The starter uses BM25 keyword search, plus a small synonym map for common themes. This is fast, requires no embedding provider, and runs over the full bundled text in memory. It will miss some conceptual matches that semantic vector search could find; answers include retrieved source chunks so you can check their context.

The Ganguli translation dates from 1883–1896. Project Gutenberg labels the volumes public domain in the USA; see `data/sources/README.md` for source links and reuse notes.
