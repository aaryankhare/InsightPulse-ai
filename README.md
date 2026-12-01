# 🎯 InsightPulse AI

**Turn messy user interviews and support calls into clear, actionable product insights.**

InsightPulse AI is a Python + Streamlit app built for product teams (with EdTech sample data included). Paste a transcript, pick a sample interview, or upload an audio recording—and it pulls out key user problems, feature requests, real quotes, and next steps in seconds.

---

## ✨ What It Does

- **Summarize Interviews Automatically:** Extracts user pain points, severity levels (`P0` / `P1` / `P2`), feature requests, and recommended actions from raw interview notes.
- **Upload Documents (up to 20 MB):** Upload `.pdf`, `.docx` (Word), `.txt`, or `.md` files and extract their text automatically so you can review or add notes before analyzing.
- **Audio & Video to Text (up to 200 MB):** Upload audio (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`) or video (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.mpeg`) recordings. Files over 25 MB (or video containers like `.mov`/`.mkv`) are automatically compressed to speech-only MP3 and split into `<25 MB` chunks via FFmpeg before transcribing with Whisper (Groq or OpenAI).
- **No Fake Quotes:** Checks every extracted quote against the original transcript word-for-word so the AI doesn't make things up.
- **Ask Questions Across All Interviews (Live RAG):** Search across the built-in samples **plus** any PDF, Word doc, pasted note, or audio/video transcript you analyzed in the session, with source citations (`[INT-005]`, `[DOC-...]`).
- **Themes & Priority Matrix:** Batch-analyze all loaded interviews to see top problem areas ranked by severity (`P0=3`, `P1=2`, `P2=1`), filterable issue backlog, and one-click **Weekly PM Digest (Markdown)** or **CSV** export.
- **Compare Prompt Versions:** Test and compare three prompt versions (`v1`, `v2`, `v3`) side-by-side with charts for accuracy, quote grounding, and speed.
- **Easy Export:** Download results as **Markdown**, **JSON**, or **CSV**, or push them straight to a **Notion** database.
- **Try Without an API Key:** Starts in **Demo Mode** with 6 built-in sample interviews so anyone can test every feature right away.

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit + Plotly
- **Validation:** Pydantic
- **AI Providers (Optional):** Groq (Llama 3.3 70B & Whisper), Google Gemini, OpenAI (GPT-4o-mini & Whisper)
- **Search:** Built-in Python TF-IDF search (no external vector database needed)
- **Export:** Markdown, JSON, Notion API

---

## 📁 Project Structure

```text
insightpulse-ai/
├── app.py                      # Main Streamlit app (5 tabs: Analyze, RAG Q&A, Priority Matrix, Evals, Mini-PRD)
├── data/
│   └── sample_transcripts.json # 6 sample EdTech learner interviews
├── src/
│   ├── schemas.py              # Data models & category/severity cleanup
│   ├── prompts.py              # Prompt templates (v1, v2, v3)
│   ├── file_ingest.py          # PDF/DOCX/TXT extraction, FFmpeg compression/chunking & upload limits
│   ├── llm_pipeline.py         # Demo mode, Groq/Gemini/OpenAI calls, Whisper & JSON repair
│   ├── rag_engine.py           # Cross-interview search & Q&A with citations
│   ├── analytics.py            # Severity-weighted PM priority matrix & weekly digest export
│   ├── notion_sync.py          # Markdown export & Notion page builder
│   └── evals.py                # Prompt benchmark & exact-quote checker
├── tests/
│   └── test_pipeline.py        # Automated tests
└── requirements.txt            # Python dependencies
```

---

## 🚀 How to Run Locally

1. **Create and activate a virtual environment**

   ```powershell
   uv venv
   .venv\Scripts\activate
   ```

2. **Install dependencies**

   ```powershell
   uv pip install -r requirements.txt
   ```

3. **Start the app**

   ```powershell
   streamlit run app.py
   ```

4. *(Optional)* **Run the tests**

   ```powershell
   uv pip install pytest
   pytest -v
   ```

> **Tip:** The app runs immediately in **Demo Mode** with no keys required. To use live AI models or transcribe audio, paste a **Groq**, **Google Gemini**, or **OpenAI** API key in the sidebar.

---

## ☁️ Deploy Free on Streamlit Community Cloud

1. Push this project to a public GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Pick your repository, branch (`main`), and main file (`app.py`).
4. Click **Deploy**.
