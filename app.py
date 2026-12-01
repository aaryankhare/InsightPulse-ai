"""InsightPulse AI — EdTech User Research & Learner Feedback Intelligence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import aggregate_insights, portfolio_to_markdown
from src.evals import is_quote_grounded, run_benchmark
from src.file_ingest import (
    DOCUMENT_EXTENSIONS,
    MAX_DOCUMENT_BYTES,
    MAX_DOCUMENT_MB,
    MAX_MEDIA_BYTES,
    MAX_MEDIA_MB,
    MEDIA_EXTENSIONS,
    WHISPER_NATIVE_EXTENSIONS,
    WHISPER_SAFE_BYTES,
    extract_text_from_document,
    format_size_mb,
    validate_upload_size,
)
from src.llm_pipeline import extract_insights, transcribe_audio
from src.notion_sync import build_notion_payload, insight_to_markdown, push_to_notion
from src.prompts import PROMPT_METADATA, build_extraction_prompt
from src.rag_engine import TranscriptRAG

st.set_page_config(
    page_title="InsightPulse AI — Learner Research Copilot",
    page_icon="🎯",
    layout="wide",
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "sample_transcripts.json"


@st.cache_data
def load_samples() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _make_custom_id(prefix: str, label: str, text: str) -> str:
    digest = hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:4].upper()
    slug = "".join(ch for ch in label.upper() if ch.isalnum())[:8]
    return f"{prefix}-{slug or digest}" if slug else f"{prefix}-{digest}"


def _upsert_custom_interview(item_id: str, title: str, persona: str, transcript: str) -> None:
    clean = transcript.strip()
    if not clean:
        return
    library: list[dict] = st.session_state["custom_interviews"]
    for existing in library:
        if existing["id"] == item_id or existing["transcript"].strip() == clean:
            existing.update({"title": title, "persona": persona, "transcript": clean})
            return
    library.append(
        {
            "id": item_id,
            "title": title,
            "persona": persona,
            "date": "Session Upload",
            "transcript": clean,
        }
    )


samples = load_samples()
sample_by_id = {s["id"]: s for s in samples}

if "analyzed_history" not in st.session_state:
    st.session_state["analyzed_history"] = {}
if "transcript_history" not in st.session_state:
    st.session_state["transcript_history"] = {s["id"]: s["transcript"] for s in samples}
if "custom_interviews" not in st.session_state:
    st.session_state["custom_interviews"] = []

# Sidebar Configuration
with st.sidebar:
    st.title("⚙️ Model & Integrations")
    provider_label = st.selectbox(
        "LLM Provider",
        [
            "Demo Mode (No API Key Needed)",
            "Groq (Llama 3.3 70B + Whisper)",
            "Google Gemini 2.5 Flash",
            "OpenAI (GPT-4o-mini + Whisper)",
        ],
    )
    provider_map = {
        "Demo Mode (No API Key Needed)": "demo",
        "Groq (Llama 3.3 70B + Whisper)": "groq",
        "Google Gemini 2.5 Flash": "gemini",
        "OpenAI (GPT-4o-mini + Whisper)": "openai",
    }
    provider = provider_map[provider_label]

    api_key = ""
    if provider != "demo":
        api_key = st.text_input(f"{provider.upper()} API Key", type="password", placeholder="Paste key...")
        if not api_key:
            st.info("Enter an API key above or switch to Demo Mode to test immediately.")

    st.divider()
    st.subheader("Notion Sync (Optional)")
    notion_token = st.text_input("Notion Integration Token", type="password", placeholder="secret_...")
    notion_db_id = st.text_input("Notion Database ID", placeholder="32-char database ID")

    st.divider()
    st.caption(
        f"Research Library: **{len(samples)}** sample + **{len(st.session_state['custom_interviews'])}** uploaded/custom"
    )
    st.caption("Built by Aaryan Khare • Python + Streamlit + Structured Prompting + RAG + AI Evals")

st.title("🎯 InsightPulse AI")
st.caption(
    "Turn raw EdTech learner interviews, documents, audio, and video calls into grounded pain points, cross-interview themes, Notion handoffs, and searchable RAG insights."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Analyze Interview",
        "2. Ask Your Research (RAG)",
        "3. Themes & Priority Matrix",
        "4. AI Evals & Prompt Lab",
        "5. Product Spec (Mini-PRD)",
    ]
)

# ============================================================================
# TAB 1: ANALYZE INTERVIEW
# ============================================================================
with tab1:
    col_in, col_out = st.columns([1.05, 1.15], gap="large")

    with col_in:
        st.subheader("Input Transcript, Document, or Media")
        input_mode = st.radio(
            "Source",
            [
                "Sample EdTech Interviews",
                "Paste Custom Transcript",
                "Upload Document (PDF / DOCX / TXT)",
                "Upload Audio / Video (MP3 / MP4 / WAV)",
            ],
            horizontal=True,
        )

        transcript_text = ""
        active_id = "custom"
        active_title = "Custom Transcript"
        is_custom_source = input_mode != "Sample EdTech Interviews"

        if input_mode == "Sample EdTech Interviews":
            choice = st.selectbox(
                "Choose a learner interview",
                options=list(sample_by_id.keys()),
                format_func=lambda k: f"{k}: {sample_by_id[k]['title']}",
            )
            active_id = choice
            active_title = sample_by_id[choice]["title"]
            st.caption(f"**Persona:** {sample_by_id[choice]['persona']} • **Date:** {sample_by_id[choice]['date']}")
            transcript_text = st.text_area(
                "Transcript",
                value=sample_by_id[choice]["transcript"],
                height=240,
            )
        elif input_mode == "Paste Custom Transcript":
            custom_label = st.text_input("Interview Title / Label (optional)", placeholder="e.g., Cohort 12 Drop-off Call")
            transcript_text = st.text_area(
                "Paste interview or support call transcript",
                height=230,
                placeholder="Interviewer: What felt hardest this week?\nLearner: ...",
            )
            if transcript_text.strip():
                active_title = custom_label.strip() or "Pasted Custom Interview"
                active_id = _make_custom_id("CUSTOM", custom_label, transcript_text)
        elif input_mode == "Upload Document (PDF / DOCX / TXT)":
            st.caption(f"Supported: `.pdf`, `.docx`, `.txt`, `.md` · **Max size: {MAX_DOCUMENT_MB} MB**")
            doc_file = st.file_uploader(
                "Upload interview notes or transcript file",
                type=list(DOCUMENT_EXTENSIONS),
            )
            if doc_file is not None:
                doc_bytes = doc_file.getvalue()
                doc_sig = f"{doc_file.name}:{len(doc_bytes)}"
                if st.session_state.get("doc_sig") != doc_sig:
                    try:
                        extracted = extract_text_from_document(doc_bytes, doc_file.name)
                        st.session_state["doc_sig"] = doc_sig
                        st.session_state["doc_text"] = extracted
                        st.session_state["doc_name"] = doc_file.name
                        st.session_state["doc_error"] = ""
                    except Exception as exc:
                        st.session_state["doc_sig"] = doc_sig
                        st.session_state["doc_text"] = ""
                        st.session_state["doc_name"] = doc_file.name
                        st.session_state["doc_error"] = str(exc)

                if st.session_state.get("doc_error"):
                    st.error(st.session_state["doc_error"])
                else:
                    st.success(f"Loaded `{doc_file.name}` ({format_size_mb(len(doc_bytes))} / {MAX_DOCUMENT_MB} MB limit)")
            transcript_text = st.text_area(
                "Extracted text (editable — you can add extra notes here)",
                value=st.session_state.get("doc_text", ""),
                height=200,
                placeholder="Upload a PDF, Word (.docx), or text file above to extract its text...",
            )
            if transcript_text.strip():
                fname = st.session_state.get("doc_name", "document")
                active_title = f"Document: {fname}"
                active_id = _make_custom_id("DOC", Path(fname).stem, transcript_text)
        else:
            st.caption(
                f"Supported audio/video: `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.mpeg` · "
                f"**Max size: {MAX_MEDIA_MB} MB** (files >24 MB or `.mov`/`.mkv`/`.avi` are auto-compressed & split into <25 MB chunks via FFmpeg)"
            )
            media_file = st.file_uploader(
                "Upload audio or video recording",
                type=list(MEDIA_EXTENSIONS),
            )
            if media_file is not None:
                media_bytes = media_file.getvalue()
                try:
                    validate_upload_size(media_bytes, media_file.name, MAX_MEDIA_BYTES)
                    st.caption(f"Ready: `{media_file.name}` ({format_size_mb(len(media_bytes))} / {MAX_MEDIA_MB} MB limit)")
                    media_ext = Path(media_file.name).suffix.lower().lstrip(".")
                    if len(media_bytes) > WHISPER_SAFE_BYTES or media_ext not in WHISPER_NATIVE_EXTENSIONS:
                        st.info(
                            "Large or video container detected — FFmpeg will automatically extract speech audio and split it into <25 MB chunks for Whisper."
                        )
                    st.session_state["media_name"] = media_file.name
                    if provider not in ("groq", "openai") or not api_key:
                        st.warning(
                            "Select **Groq** or **OpenAI** with an API key in the sidebar to transcribe audio/video via Whisper."
                        )
                    elif st.button("Transcribe Audio / Video with Whisper"):
                        status_box = st.empty()
                        with st.spinner("Preparing audio & transcribing via Whisper..."):
                            try:
                                def _on_chunk(idx: int, total: int) -> None:
                                    status_box.caption(f"Transcribing chunk {idx} of {total}...")

                                transcript_text = transcribe_audio(
                                    media_bytes,
                                    media_file.name,
                                    provider,
                                    api_key,
                                    progress_callback=_on_chunk,
                                )
                                status_box.empty()
                                st.session_state["transcribed_text"] = transcript_text
                            except Exception as exc:
                                status_box.empty()
                                st.error(f"Transcription error: {exc}")
                except ValueError as exc:
                    st.error(str(exc))
            transcript_text = st.text_area(
                "Transcribed text (editable — you can add extra notes here)",
                value=st.session_state.get("transcribed_text", ""),
                height=200,
            )
            if transcript_text.strip():
                mname = st.session_state.get("media_name", "recording")
                active_title = f"Recording: {mname}"
                active_id = _make_custom_id("MEDIA", Path(mname).stem, transcript_text)

        prompt_version = st.selectbox(
            "Prompt Version",
            ["v3", "v2", "v1"],
            format_func=lambda v: PROMPT_METADATA[v]["name"],
        )
        st.caption(PROMPT_METADATA[prompt_version]["description"])

        run_btn = st.button("Extract Structured Insights", type="primary", width="stretch")

    with col_out:
        st.subheader("Structured PM Output")
        if run_btn:
            if not transcript_text.strip():
                st.warning("Please provide a transcript first.")
            else:
                with st.spinner("Extracting insights & verifying quote grounding..."):
                    try:
                        insight = extract_insights(
                            transcript_text,
                            interview_id=active_id,
                            prompt_version=prompt_version,
                            provider=provider,
                            api_key=api_key,
                        )
                        st.session_state["last_insight"] = insight
                        st.session_state["last_transcript"] = transcript_text
                        st.session_state["analyzed_history"][active_id] = insight
                        st.session_state["transcript_history"][active_id] = transcript_text
                        if is_custom_source:
                            _upsert_custom_interview(
                                active_id, active_title, insight.learner_persona, transcript_text
                            )
                    except Exception as exc:
                        st.error(f"Extraction failed: {exc}")

        insight = st.session_state.get("last_insight")
        src_text = st.session_state.get("last_transcript", "")

        if insight:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Sentiment", insight.overall_sentiment)
            m2.metric("Pain Points", len(insight.pain_points))
            m3.metric("Latency", f"{insight.latency_ms} ms")
            grounded_n = sum(1 for p in insight.pain_points if is_quote_grounded(p.verbatim_quote, src_text))
            ground_pct = int(round((grounded_n / max(len(insight.pain_points), 1)) * 100)) if insight.pain_points else 0
            m4.metric("Quote Grounded", f"{ground_pct}%")

            st.markdown(f"**Persona:** {insight.learner_persona}")
            if insight.fallback_used:
                st.caption("ℹ️ JSON repair fallback normalized the LLM output automatically.")
            st.info(insight.summary)

            st.markdown("#### Prioritized Pain Points")
            for pp in insight.pain_points:
                is_exact = is_quote_grounded(pp.verbatim_quote, src_text)
                badge = "🟢 Exact Quote Verified" if is_exact else "🟠 Paraphrased / Unverified"
                with st.container(border=True):
                    st.markdown(f"**[{pp.severity}] {pp.title}** · `{pp.category}` · {badge}")
                    st.caption(f"“{pp.verbatim_quote}”")
                    st.markdown(f"**Recommended Action:** {pp.recommended_action}")

            if insight.feature_requests:
                st.markdown("#### Feature Requests")
                for fr in insight.feature_requests:
                    st.markdown(f"- **{fr.request}** *(Segment: {fr.user_segment} | Impact: {fr.impact_hint})*")

            if insight.action_items:
                st.markdown("#### Next Action Items")
                for act in insight.action_items:
                    st.markdown(f"- [ ] {act}")

            st.divider()
            exp1, exp2, exp3 = st.columns(3)
            md_text = insight_to_markdown(insight)
            exp1.download_button(
                "Download Markdown",
                data=md_text,
                file_name=f"{insight.interview_id}_synthesis.md",
                mime="text/markdown",
                width="stretch",
            )
            exp2.download_button(
                "Download JSON",
                data=insight.model_dump_json(indent=2),
                file_name=f"{insight.interview_id}_synthesis.json",
                mime="application/json",
                width="stretch",
            )
            if exp3.button("Push to Notion", width="stretch"):
                if notion_token and notion_db_id:
                    try:
                        res = push_to_notion(insight, notion_token, notion_db_id)
                        st.success(f"Created Notion page: {res.get('url', 'Success')}")
                    except Exception as exc:
                        st.error(f"Notion API error: {exc}")
                else:
                    st.warning("Add Notion Token & Database ID in the sidebar. Previewing exact payload below:")
                    st.json(build_notion_payload(insight, "YOUR_DATABASE_ID"))
        else:
            st.info("Click **Extract Structured Insights** on the left to inspect pain points, verbatim quote grounding, and Notion export.")

# ============================================================================
# TAB 2: ASK YOUR RESEARCH (RAG)
# ============================================================================
with tab2:
    st.subheader("Ask Cross-Interview Questions (TF-IDF RAG + Source Citations)")
    custom_list = st.session_state["custom_interviews"]
    all_corpus = samples + custom_list

    st.caption(
        f"Currently indexing **{len(samples)} built-in interviews** + **{len(custom_list)} uploaded/custom transcripts** from Tab 1."
    )

    scope_options = ["All Loaded Interviews", "Built-in Samples Only"]
    if custom_list:
        scope_options.append("Uploaded / Custom Only")
    rag_scope = st.radio("Search Scope", scope_options, horizontal=True)

    if rag_scope == "Built-in Samples Only":
        active_corpus = samples
    elif rag_scope == "Uploaded / Custom Only":
        active_corpus = custom_list
    else:
        active_corpus = all_corpus

    with st.expander(f"View Indexed Research Library ({len(active_corpus)} transcripts)"):
        for item in active_corpus:
            st.markdown(f"- **`{item['id']}`** — {item.get('title', 'Untitled')} *({item.get('persona', 'Learner')})*")
        if custom_list and st.button("Clear Uploaded / Custom Transcripts"):
            st.session_state["custom_interviews"] = []
            st.rerun()

    rag = TranscriptRAG(active_corpus)
    preset_q = st.selectbox(
        "Try a PM research question (or type your own below)",
        [
            "Why are working professionals falling behind or thinking of pausing?",
            "What frustrates learners about TA doubt support and mock interviews?",
            "What causes anxiety during EMI checkout and refund policies?",
            "What mobile UI or code judge bugs are blocking learners?",
        ],
    )
    user_q = st.text_input("Your Question", value=preset_q)

    if st.button("Search & Synthesize Answer", type="primary"):
        with st.spinner("Retrieving relevant interview excerpts..."):
            answer, hits = rag.answer_question(user_q, provider=provider, api_key=api_key, top_k=4)
        st.markdown(answer)
        if hits:
            st.markdown("#### Retrieved Source Chunks")
            for h in hits:
                with st.container(border=True):
                    st.markdown(f"**{h.interview_id}** · {h.persona} · **Similarity:** `{h.score}`")
                    st.write(f"“{h.text}”")

# ============================================================================
# TAB 3: THEMES & PRIORITY MATRIX
# ============================================================================
with tab3:
    st.subheader("Cross-Interview Themes & PM Priority Matrix")
    st.caption(
        "Aggregates pain points across analyzed interviews, ranks product areas by severity-weighted impact (P0=3, P1=2, P2=1), and exports a weekly PM digest."
    )

    combined_corpus = samples + st.session_state["custom_interviews"]
    if st.button("Batch Analyze All Loaded Interviews", type="primary"):
        with st.spinner(f"Analyzing {len(combined_corpus)} interviews..."):
            for item in combined_corpus:
                ins = extract_insights(
                    item["transcript"],
                    interview_id=item["id"],
                    prompt_version="v3",
                    provider=provider,
                    api_key=api_key,
                )
                st.session_state["analyzed_history"][item["id"]] = ins
                st.session_state["transcript_history"][item["id"]] = item["transcript"]

    analyzed_list = list(st.session_state["analyzed_history"].values())
    if not analyzed_list:
        st.info(
            "No interviews analyzed yet in this session. Click **Batch Analyze All Loaded Interviews** above, or analyze interviews one-by-one in Tab 1."
        )
    else:
        agg = aggregate_insights(
            analyzed_list, transcripts_by_id=st.session_state["transcript_history"]
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Interviews Analyzed", agg["total_interviews"])
        k2.metric("Total Pain Points", agg["total_pain_points"])
        k3.metric("P0 Critical Issues", agg["p0_count"])
        k4.metric("Quote Grounding Rate", f"{agg['grounding_rate_pct']}%")

        if agg["category_rows"]:
            df_cat = pd.DataFrame(agg["category_rows"])
            df_cat_melt = df_cat.melt(
                id_vars="Category",
                value_vars=["P0 - Critical", "P1 - High", "P2 - Medium"],
                var_name="Severity",
                value_name="Count",
            )
            fig_cat = px.bar(
                df_cat_melt,
                x="Count",
                y="Category",
                color="Severity",
                orientation="h",
                barmode="stack",
                color_discrete_map={
                    "P0 - Critical": "#ef4444",
                    "P1 - High": "#f59e0b",
                    "P2 - Medium": "#3b82f6",
                },
                title="Pain Points by Product Area & Severity",
            )
            st.plotly_chart(fig_cat, width="stretch")

            st.markdown("#### Product Area Priority Ranking")
            st.dataframe(df_cat, width="stretch", hide_index=True)

        if agg["backlog_rows"]:
            st.markdown("#### Prioritized Pain-Point Backlog")
            df_backlog = pd.DataFrame(agg["backlog_rows"])
            f1, f2 = st.columns(2)
            sev_filter = f1.multiselect(
                "Filter by Severity",
                options=["P0 - Critical", "P1 - High", "P2 - Medium"],
                default=["P0 - Critical", "P1 - High", "P2 - Medium"],
            )
            cat_options = sorted(df_backlog["Category"].unique().tolist())
            cat_filter = f2.multiselect("Filter by Category", options=cat_options, default=cat_options)
            filtered_df = df_backlog[
                df_backlog["Severity"].isin(sev_filter) & df_backlog["Category"].isin(cat_filter)
            ]
            st.dataframe(filtered_df, width="stretch", hide_index=True)

            d1, d2 = st.columns(2)
            digest_md = portfolio_to_markdown(
                analyzed_list, transcripts_by_id=st.session_state["transcript_history"]
            )
            d1.download_button(
                "Download Weekly PM Digest (Markdown)",
                data=digest_md,
                file_name="weekly_research_digest.md",
                mime="text/markdown",
                width="stretch",
            )
            d2.download_button(
                "Download Backlog (CSV)",
                data=filtered_df.to_csv(index=False),
                file_name="prioritized_pain_points.csv",
                mime="text/csv",
                width="stretch",
            )

        if agg["feature_rows"]:
            st.markdown("#### Feature Requests Rollup")
            st.dataframe(pd.DataFrame(agg["feature_rows"]), width="stretch", hide_index=True)

# ============================================================================
# TAB 4: AI EVALS & PROMPT LAB
# ============================================================================
with tab4:
    st.subheader("Prompt Engineering Benchmark: v1 vs. v2 vs. v3")
    st.caption(
        "Evaluates all 6 EdTech interviews on Schema Validity, Exact Quote Grounding (anti-hallucination), Category Recall, and Latency."
    )

    eval_mode = "demo" if provider == "demo" or not api_key else provider
    if eval_mode == "demo":
        st.info("Running deterministic Demo Benchmark across v1/v2/v3. Add a Groq, Gemini, or OpenAI key in the sidebar to benchmark live LLM responses.")

    if st.button("Run Prompt Evaluation Suite (6 Interviews × 3 Versions)", type="primary"):
        with st.spinner("Running benchmark..."):
            results = run_benchmark(samples, provider=eval_mode, api_key=api_key)
        st.session_state["eval_results"] = results

    results = st.session_state.get("eval_results") or run_benchmark(samples, provider="demo")

    summary_rows = [
        {
            "Prompt Version": ver,
            "Schema Validity (%)": stats["schema_validity_pct"],
            "Quote Grounding (%)": stats["quote_grounding_pct"],
            "Category Recall (%)": stats["category_recall_pct"],
            "Avg Latency (ms)": stats["avg_latency_ms"],
        }
        for ver, stats in results.items()
    ]
    df_sum = pd.DataFrame(summary_rows)
    st.dataframe(df_sum, width="stretch", hide_index=True)

    melted = df_sum.melt(
        id_vars="Prompt Version",
        value_vars=["Schema Validity (%)", "Quote Grounding (%)", "Category Recall (%)"],
        var_name="Metric",
        value_name="Score (%)",
    )
    fig = px.bar(
        melted,
        x="Prompt Version",
        y="Score (%)",
        color="Metric",
        barmode="group",
        range_y=[0, 105],
        title="Prompt Iteration Impact on Quality & Grounding",
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Inspect Exact System Prompts (v1 -> v2 -> v3)"):
        ver_inspect = st.selectbox("View prompt template", ["v3", "v2", "v1"], key="inspect_ver")
        sys_p, _ = build_extraction_prompt("<TRANSCRIPT>", ver_inspect)
        st.code(sys_p, language="text")

# ============================================================================
# TAB 5: PRODUCT SPEC (MINI-PRD)
# ============================================================================
with tab5:
    st.subheader("Mini-PRD: InsightPulse AI for EdTech Product Teams")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            **1. Problem Statement**
            EdTech PMs collect dozens of learner interviews, mentorship feedback calls, and support tickets every week, but manual synthesis takes hours and key churn signals (like late-night TA gaps or confusing EMI terms) get buried in raw docs.

            **2. Target Users**
            - **Product Managers:** Need fast P0/P1 pain-point triage backed by verbatim user quotes and cross-interview priority scoring.
            - **Curriculum & Mentor Ops:** Need recurring insights on class pacing and TA quality.

            **3. Explicit Non-Goals (MVP Scope)**
            - Not a full CRM or live video-conferencing recorder bot.
            - Does not auto-create Jira engineering tickets without human PM review.
            """
        )
    with c2:
        st.markdown(
            """
            **4. Success Metrics & AI Guardrails**
            - **Quote Grounding Rate (`100%` target):** Every extracted quote must exist verbatim in the transcript (prevents LLM hallucination).
            - **Schema Validity (`>98%`):** Strict Pydantic contract with automatic JSON fence/comma repair fallback.
            - **PM Time Saved:** Reduce per-interview synthesis, backlog prioritization, and Notion formatting from ~35 mins to <2 mins.

            **5. Key Technical Trade-Offs**
            - Chose pure-Python TF-IDF RAG over heavy C++ vector DBs for instant startup, live session indexing of uploaded docs/media, and deterministic citations.
            - Built Demo Mode so stakeholders can evaluate the UX, priority matrix, and eval pipeline without needing private API keys.
            """
        )
