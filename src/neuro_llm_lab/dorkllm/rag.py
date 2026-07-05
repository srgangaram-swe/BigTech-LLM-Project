"""A local retrieval-grounded chat layer for the dorkLLM web app.

This is deliberately honest: it is not pretending a small synthetic BCI decoder
is a general-purpose text LLM. It gives the web app a useful local brain by
retrieving from reports, configs, and docs, then drafting grounded responses. If
an OpenAI-compatible chat endpoint is configured, it can hand the same context to
that model for generation.
"""

from __future__ import annotations

import json
import os
import textwrap
import urllib.error
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    """One retrieved text chunk with a stable source label."""

    source: str
    text: str
    score: float


class DorkLLMChat:
    """Small RAG assistant over local project artifacts."""

    def __init__(self, root: str | Path = "."):
        self.root = Path(root).resolve()
        self._chunks = _load_chunks(self.root)
        texts = [chunk.text for chunk in self._chunks] or ["empty project"]
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=12000)
        self._matrix = self._vectorizer.fit_transform(texts)

    @property
    def corpus_size(self) -> int:
        return len(self._chunks)

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        q = self._vectorizer.transform([query])
        sims = cosine_similarity(q, self._matrix).ravel()
        order = np.argsort(sims)[::-1][:k]
        return [
            RetrievedChunk(
                source=self._chunks[i].source,
                text=self._chunks[i].text,
                score=float(sims[i]),
            )
            for i in order
            if sims[i] > 0
        ]

    def chat(self, message: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        retrieved = self.retrieve(message, k=6)
        provider_answer = self._provider_answer(message, retrieved, history or [])
        answer = provider_answer or self._local_answer(message, retrieved)
        return {
            "answer": answer,
            "citations": [
                {"source": chunk.source, "score": round(chunk.score, 4)} for chunk in retrieved
            ],
            "mode": "provider" if provider_answer else "local-rag",
            "corpus_size": self.corpus_size,
        }

    def _local_answer(self, message: str, chunks: list[RetrievedChunk]) -> str:
        lowered = message.lower()
        metrics = _load_best_metrics(self.root)
        parts: list[str] = []
        if any(word in lowered for word in ("better", "improve", "good", "frontier", "scale")):
            parts.append(
                "The highest-leverage next move is to scale the data and use the "
                "`configs/dorkllm.yaml` path: 2,400 trials, 32 channels, 12 simulated "
                "subjects, a 6-layer gated transformer, and next-window pretraining."
            )
        if metrics:
            parts.append(
                "From the tracked single-seed sweep, next-window pretraining is the "
                f"current best transformer variant at {metrics['accuracy']:.4f} "
                f"trial accuracy with macro F1 {metrics['f1_macro']:.4f}."
            )
        if any(word in lowered for word in ("web", "ui", "frontend", "chat", "app")):
            parts.append(
                "This local chat UI is retrieval-grounded: it reads the project docs, "
                "configs, and reports before answering, then returns source citations "
                "so you can inspect the evidence."
            )
        if not parts:
            parts.append(
                "I found the most relevant project context below and synthesized a "
                "grounded answer from it."
            )
        if chunks:
            evidence = "; ".join(f"{chunk.source} ({chunk.score:.2f})" for chunk in chunks[:3])
            parts.append(f"Top local evidence: {evidence}.")
            snippet = _squash(chunks[0].text, width=360)
            parts.append(f"Most relevant note: {snippet}")
        else:
            parts.append("I did not find a strong local citation for that question yet.")
        return "\n\n".join(parts)

    def _provider_answer(
        self,
        message: str,
        chunks: list[RetrievedChunk],
        history: list[dict[str, str]],
    ) -> str | None:
        base_url = os.getenv("DORKLLM_OPENAI_BASE_URL")
        api_key = os.getenv("DORKLLM_API_KEY")
        model = os.getenv("DORKLLM_MODEL", "dorkllm-local")
        if not base_url or not api_key:
            return None
        context = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are dorkLLM, a research copilot for this neural signal "
                    "transformer repo. Answer from the supplied local context and "
                    "be explicit when evidence is missing."
                ),
            },
            *history[-6:],
            {"role": "user", "content": f"Question: {message}\n\nLocal context:\n{context}"},
        ]
        payload = json.dumps({"model": model, "messages": messages, "temperature": 0.3}).encode()
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None


@dataclass
class _Chunk:
    source: str
    text: str


def _load_chunks(root: Path) -> list[_Chunk]:
    paths: list[Path] = []
    patterns = [
        "README.md",
        "ROADMAP.md",
        "CHANGELOG.md",
        "configs/*.yaml",
        "docs/*.md",
        "reports/example/**/*.md",
        "reports/example/**/*.json",
        "reports/smoke/**/*.md",
        "reports/smoke/**/*.json",
    ]
    for pattern in patterns:
        paths.extend(sorted(root.glob(pattern)))

    chunks: list[_Chunk] = []
    for path in paths:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        text = _read_text(path)
        for i, chunk in enumerate(_chunk_text(text)):
            chunks.append(_Chunk(source=f"{rel}#{i + 1}", text=chunk))
    return chunks


def _read_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix == ".json":
        with suppress(json.JSONDecodeError):
            raw = json.dumps(json.loads(raw), indent=2)
    return raw


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 160) -> list[str]:
    clean = "\n".join(line.rstrip() for line in text.splitlines() if line.strip())
    if len(clean) <= chunk_size:
        return [clean] if clean else []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def _load_best_metrics(root: Path) -> dict[str, float] | None:
    summary = root / "reports" / "example" / "benchmark_sweep" / "summary.json"
    if not summary.exists():
        return None
    try:
        rows = json.loads(summary.read_text(encoding="utf-8"))["runs"]
    except (KeyError, json.JSONDecodeError):
        return None
    best = max(rows, key=lambda row: float(row.get("transformer_accuracy") or 0.0))
    return {
        "accuracy": float(best.get("transformer_accuracy") or 0.0),
        "f1_macro": float(best.get("transformer_f1_macro") or 0.0),
    }


def _squash(text: str, width: int = 360) -> str:
    squashed = " ".join(text.split())
    return textwrap.shorten(squashed, width=width, placeholder="...")
