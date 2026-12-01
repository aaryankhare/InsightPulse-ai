"""Lightweight pure-Python TF-IDF RAG engine with cited source chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.llm_pipeline import _call_gemini, _call_openai_compatible

_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is",
    "was", "are", "were", "it", "that", "this", "i", "my", "me", "we", "our",
    "you", "your", "they", "them", "at", "by", "from", "as", "be", "but", "so",
    "if", "when", "what", "how", "why", "who", "about", "into", "because", "just",
}


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [w for w in words if w not in _STOPWORDS and len(w) > 1]
    bigrams = [f"{filtered[i]}_{filtered[i+1]}" for i in range(len(filtered) - 1)]
    return filtered + bigrams


@dataclass
class RetrievedChunk:
    interview_id: str
    title: str
    persona: str
    text: str
    score: float


class TranscriptRAG:
    """In-memory TF-IDF retriever + grounded answer synthesizer over user interviews."""

    def __init__(self, interviews: list[dict[str, str]]) -> None:
        self.chunks: list[dict[str, str]] = []
        for item in interviews:
            transcript = (item.get("transcript") or "").strip()
            if not transcript:
                continue
            item_id = item.get("id", "CUSTOM")
            title = item.get("title", item_id)
            persona = item.get("persona", "Uploaded / Custom")
            lines = [ln.strip() for ln in transcript.split("\n") if ln.strip()]
            # Split speaker turns into sentence chunks for sharper retrieval
            for ln in lines:
                if ln.lower().startswith("interviewer:"):
                    continue
                sents = re.split(r"(?<=[.!?])\s+", ln)
                buf = ""
                for s in sents:
                    if len(buf) + len(s) < 260:
                        buf = f"{buf} {s}".strip()
                    else:
                        if buf:
                            self.chunks.append(
                                {
                                    "interview_id": item_id,
                                    "title": title,
                                    "persona": persona,
                                    "text": buf,
                                }
                            )
                        buf = s
                if buf:
                    self.chunks.append(
                        {
                            "interview_id": item_id,
                            "title": title,
                            "persona": persona,
                            "text": buf,
                        }
                    )

        self._doc_tokens = [_tokenize(f"{c['title']} {c['persona']} {c['text']}") for c in self.chunks]
        self._idf = self._compute_idf(self._doc_tokens)
        self._doc_vecs = [self._tfidf_vec(toks) for toks in self._doc_tokens]

    def _compute_idf(self, docs: list[list[str]]) -> dict[str, float]:
        n_docs = max(len(docs), 1)
        df: Counter[str] = Counter()
        for doc in docs:
            for term in set(doc):
                df[term] += 1
        return {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    def _tfidf_vec(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {t: (c / total) * self._idf.get(t, 1.0) for t, c in counts.items()}

    @staticmethod
    def _cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        common = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[k] * v2[k] for k in common)
        n1 = math.sqrt(sum(val * val for val in v1.values()))
        n2 = math.sqrt(sum(val * val for val in v2.values()))
        if n1 == 0 or n2 == 0:
            return 0.0
        return dot / (n1 * n2)

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        q_vec = self._tfidf_vec(_tokenize(query))
        scored: list[RetrievedChunk] = []
        for chunk, d_vec in zip(self.chunks, self._doc_vecs):
            score = self._cosine(q_vec, d_vec)
            if score > 0:
                scored.append(
                    RetrievedChunk(
                        interview_id=chunk["interview_id"],
                        title=chunk["title"],
                        persona=chunk["persona"],
                        text=chunk["text"],
                        score=round(score, 3),
                    )
                )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def answer_question(
        self,
        query: str,
        *,
        provider: str = "demo",
        api_key: str = "",
        top_k: int = 4,
    ) -> tuple[str, list[RetrievedChunk]]:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return (
                "No matching evidence found in the loaded interview transcripts. Try broader terms like 'pacing', 'TA', 'mock interview', 'EMI', or 'mobile'.",
                [],
            )

        context_block = "\n\n".join(
            f"[{h.interview_id} | {h.persona}] {h.text}" for h in hits
        )

        if provider != "demo" and api_key.strip():
            system_prompt = (
                "You are an AI Product Manager answering a research question strictly from retrieved interview excerpts. "
                "Cite interview IDs like [INT-001] for every claim. Never invent facts outside the provided context."
            )
            user_prompt = f"QUESTION: {query}\n\nRETRIEVED INTERVIEW EXCERPTS:\n{context_block}"
            if provider == "groq":
                ans = _call_openai_compatible(
                    "https://api.groq.com/openai/v1",
                    "llama-3.3-70b-versatile",
                    api_key.strip(),
                    system_prompt,
                    user_prompt,
                )
                return ans, hits
            if provider == "openai":
                ans = _call_openai_compatible(
                    "https://api.openai.com/v1",
                    "gpt-4o-mini",
                    api_key.strip(),
                    system_prompt,
                    user_prompt,
                )
                return ans, hits
            if provider == "gemini":
                ans = _call_gemini(api_key.strip(), system_prompt, user_prompt)
                return ans, hits

        # Grounded deterministic synthesis in Demo Mode
        cited_ids = ", ".join(dict.fromkeys(h.interview_id for h in hits))
        bullets = [f"- **[{h.interview_id}]** ({h.persona}): \"{h.text}\"" for h in hits]
        synth = (
            f"**Grounded Research Summary (from {len(hits)} retrieved excerpts across {cited_ids}):**\n\n"
            + "\n".join(bullets)
            + f"\n\n**PM Takeaway:** Top signal comes from **[{hits[0].interview_id}]** (similarity `{hits[0].score}`). "
            "Review the cited quotes above before prioritizing product or ops fixes."
        )
        return synth, hits
