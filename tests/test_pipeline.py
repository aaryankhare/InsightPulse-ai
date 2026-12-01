"""Unit and integration tests for InsightPulse AI pipeline, RAG, Notion, and Evals."""

from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import pytest

from src.analytics import aggregate_insights, portfolio_to_markdown
from src.evals import is_quote_grounded, run_benchmark
from src.file_ingest import (
    MAX_DOCUMENT_BYTES,
    MAX_MEDIA_BYTES,
    extract_text_from_document,
    prepare_media_chunks_for_whisper,
)
from src.llm_pipeline import extract_insights, parse_insight_json, transcribe_audio
from src.notion_sync import build_notion_payload, insight_to_markdown
from src.rag_engine import TranscriptRAG


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_transcripts.json"
SAMPLES = json.loads(DATA_PATH.read_text(encoding="utf-8"))


def test_parse_insight_json_repairs_fences_and_trailing_comma():
    raw = """Here is the JSON:
    ```json
    {
      "learner_persona": "Backend Dev",
      "overall_sentiment": "Mixed",
      "summary": "Learner struggles with late-night assignment doubts.",
      "pain_points": [
        {
          "title": "Slow overnight TA support",
          "category": "mentorship",
          "severity": "high",
          "verbatim_quote": "waiting until the next afternoon for a TA reply kills my momentum.",
          "recommended_action": "Add hint-first AI bot for late-night doubts."
        },
      ],
      "feature_requests": [],
      "action_items": ["Pilot AI hint bot"]
    }
    ```"""
    parsed = parse_insight_json(
        raw,
        interview_id="INT-TEST",
        prompt_version="v3",
        provider="groq",
        latency_ms=420,
    )
    assert parsed.fallback_used is True
    assert parsed.pain_points[0].category == "Doubt Support"
    assert parsed.pain_points[0].severity == "P1 - High"


def test_demo_v3_all_quotes_are_verbatim_substrings():
    for item in SAMPLES:
        insight = extract_insights(
            item["transcript"],
            interview_id=item["id"],
            prompt_version="v3",
            provider="demo",
        )
        assert insight.pain_points, f"Expected pain points for {item['id']}"
        for pp in insight.pain_points:
            assert is_quote_grounded(pp.verbatim_quote, item["transcript"]), (
                f"Quote not grounded in {item['id']}: {pp.verbatim_quote}"
            )


def test_eval_benchmark_shows_v3_beats_v1_on_grounding_and_recall():
    results = run_benchmark(SAMPLES, versions=("v1", "v2", "v3"), provider="demo")
    assert results["v3"]["schema_validity_pct"] == 100.0
    assert results["v3"]["quote_grounding_pct"] == 100.0
    assert results["v3"]["category_recall_pct"] > results["v1"]["category_recall_pct"]
    assert results["v3"]["quote_grounding_pct"] > results["v1"]["quote_grounding_pct"]


def test_rag_retrieves_relevant_interview_with_citations():
    rag = TranscriptRAG(SAMPLES)
    answer, hits = rag.answer_question("Why did someone almost cancel over EMI and refund terms?")
    assert hits, "RAG should return relevant excerpts"
    assert hits[0].interview_id == "INT-005"
    assert "INT-005" in answer


def test_notion_payload_and_markdown_export():
    item = SAMPLES[0]
    insight = extract_insights(item["transcript"], interview_id=item["id"], prompt_version="v3", provider="demo")
    md = insight_to_markdown(insight)
    assert "INT-001" in md
    assert "Pain Points" in md
    payload = build_notion_payload(insight, "db_123")
    assert payload["parent"]["database_id"] == "db_123"
    assert len(payload["children"]) >= 2


def test_streamlit_app_renders_and_extracts_without_error():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    # Click "Extract Structured Insights" primary button on Tab 1
    extract_btn = [b for b in at.button if b.label == "Extract Structured Insights"][0]
    extract_btn.click().run()
    assert not at.exception
    assert "last_insight" in at.session_state

    # Switch input modes to verify Document & Media upload UIs render cleanly
    [r for r in at.radio if r.label == "Source"][0].set_value("Upload Document (PDF / DOCX / TXT)").run()
    assert not at.exception
    [r for r in at.radio if r.label == "Source"][0].set_value("Upload Audio / Video (MP3 / MP4 / WAV)").run()
    assert not at.exception

    # Paste a custom transcript, extract it, and confirm it gets indexed into custom_interviews for RAG
    [r for r in at.radio if r.label == "Source"][0].set_value("Paste Custom Transcript").run()
    [ta for ta in at.text_area if "Paste interview" in ta.label][0].set_value(
        "Learner: The scholarship portal link expired before I could upload my payslip."
    ).run()
    [b for b in at.button if b.label == "Extract Structured Insights"][0].click().run()
    assert not at.exception
    assert len(at.session_state["custom_interviews"]) == 1

    # Run Batch Analyze All Loaded Interviews on Tab 3 (Themes & Priority Matrix)
    [b for b in at.button if b.label == "Batch Analyze All Loaded Interviews"][0].click().run()
    assert not at.exception
    assert len(at.session_state["analyzed_history"]) >= len(SAMPLES) + 1


def _make_minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(buf)


def _make_minimal_docx(paragraphs: list[str]) -> bytes:
    paras_xml = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paras_xml}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def test_document_ingestion_txt_pdf_docx():
    assert extract_text_from_document(b"Learner: Needs better pacing.", "notes.txt") == "Learner: Needs better pacing."
    docx_bytes = _make_minimal_docx(["Interviewer: Any blockers?", "Learner: TA replies take too long."])
    assert "TA replies take too long." in extract_text_from_document(docx_bytes, "interview.docx")
    pdf_bytes = _make_minimal_pdf("Learner struggled with EMI checkout")
    assert "EMI checkout" in extract_text_from_document(pdf_bytes, "feedback.pdf")


def test_upload_size_limits_and_invalid_formats():
    with pytest.raises(ValueError, match="exceeds the 20 MB limit"):
        extract_text_from_document(b"a" * (MAX_DOCUMENT_BYTES + 1), "huge.txt")

    with pytest.raises(ValueError, match="Legacy .doc"):
        extract_text_from_document(b"dummy", "old_notes.doc")

    with pytest.raises(ValueError, match="exceeds the 200 MB limit"):
        transcribe_audio(b"0" * (MAX_MEDIA_BYTES + 1), "call.mp4", "groq", "fake_key")

    with pytest.raises(ValueError, match="Unsupported media type"):
        transcribe_audio(b"1234", "video.flv", "groq", "fake_key")


def _make_wav_bytes(seconds: int = 3, sample_rate: int = 16000) -> bytes:
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * sample_rate * seconds)
    return buf.getvalue()


def test_ffmpeg_compresses_and_splits_oversized_media(monkeypatch):
    wav_bytes = _make_wav_bytes(seconds=3)

    # Force FFmpeg compression + multi-chunk splitting with a tiny threshold
    chunks = prepare_media_chunks_for_whisper(
        wav_bytes,
        "long_interview.wav",
        max_chunk_bytes=8000,
        chunk_seconds=1,
    )
    assert len(chunks) >= 2
    assert all(name.endswith(".mp3") and len(data) > 0 for name, data in chunks)

    # Also verify transcribe_audio stitches multi-chunk Whisper replies in order
    class _FakeResp:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"text": f"Chunk {self.idx} transcript."}

    call_count = {"n": 0}
    progress_events: list[tuple[int, int]] = []

    def _fake_post(*args, **kwargs):
        call_count["n"] += 1
        return _FakeResp(call_count["n"])

    import src.llm_pipeline as lp

    monkeypatch.setattr(
        lp,
        "prepare_media_chunks_for_whisper",
        lambda b, fn: [("p1.mp3", b"1"), ("p2.mp3", b"2")],
    )
    monkeypatch.setattr(lp.requests, "post", _fake_post)

    merged = transcribe_audio(
        wav_bytes,
        "long_interview.mp4",
        "groq",
        "fake_key",
        progress_callback=lambda idx, total: progress_events.append((idx, total)),
    )
    assert merged == "Chunk 1 transcript.\n\nChunk 2 transcript."
    assert progress_events == [(1, 2), (2, 2)]


def test_rag_indexes_custom_uploaded_transcripts():
    corpus = SAMPLES + [
        {
            "id": "DOC-PAYSLIP",
            "transcript": "Learner: The scholarship portal link expired before I could submit my payslip document.",
        }
    ]
    rag = TranscriptRAG(corpus)
    answer, hits = rag.answer_question("What happened with the scholarship payslip link?")
    assert hits
    assert hits[0].interview_id == "DOC-PAYSLIP"
    assert "DOC-PAYSLIP" in answer


def test_analytics_aggregates_and_exports_digest():
    insights = [
        extract_insights(item["transcript"], interview_id=item["id"], prompt_version="v3", provider="demo")
        for item in SAMPLES
    ]
    by_id = {item["id"]: item["transcript"] for item in SAMPLES}
    agg = aggregate_insights(insights, transcripts_by_id=by_id)
    assert agg["total_interviews"] == len(SAMPLES)
    assert agg["total_pain_points"] > 0
    assert agg["grounding_rate_pct"] == 100.0
    assert agg["category_rows"][0]["Priority Score"] >= agg["category_rows"][-1]["Priority Score"]

    digest = portfolio_to_markdown(insights, transcripts_by_id=by_id)
    assert "Weekly User Research Synthesis Digest" in digest
    assert "Prioritized Action Backlog" in digest


