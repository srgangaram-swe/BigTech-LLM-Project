from __future__ import annotations

from neuro_llm_lab.dorkllm.rag import DorkLLMChat


def test_dorkllm_retrieves_local_benchmark_context():
    chat = DorkLLMChat(".")

    chunks = chat.retrieve("best transformer benchmark next-window", k=3)
    out = chat.chat("What is the strongest benchmark result?")

    assert chunks
    assert out["mode"] == "local-rag"
    assert out["citations"]
    assert "0.8592" in out["answer"]
