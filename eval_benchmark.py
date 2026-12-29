"""Held-out 70/30 evaluation comparing Generic Baseline vs Sklearn + PyTorch Style-RAG."""

from __future__ import annotations

import time
from typing import Dict, Sequence

from pii import ChatTurn
from pytorch_model import PyTorchStyleReranker
from style_ml import SklearnStyleRAG


def run_heldout_benchmark(
    turns: Sequence[ChatTurn],
    target_speaker: str,
) -> Dict[str, float | int | str]:
    target_turns = [
        t for t in turns if not target_speaker or t.speaker.lower() == target_speaker.lower()
    ]
    if len(target_turns) < 4:
        return {"error": "Need at least 4 turns from target speaker"}

    split_idx = max(2, int(len(target_turns) * 0.7))
    held_out = target_turns[split_idx:]
    held_ids = {id(t) for t in held_out}
    train_subset = [t for t in turns if id(t) not in held_ids]

    rag = SklearnStyleRAG()
    nn_reranker = PyTorchStyleReranker()

    t0 = time.perf_counter()
    rag.fit(train_subset, target_speaker)
    train_stats = nn_reranker.train_contrastive(train_subset, epochs=35)
    target_train = [t for t in train_subset if not target_speaker or t.speaker.lower() == target_speaker.lower()]

    baseline_text = "Thank you for reaching out. I will review the details and follow up shortly."
    base_scores = []
    rag_scores = []

    for test_turn in held_out:
        base_nn = max(0.0, nn_reranker.neural_similarity(baseline_text, target_train))
        base_clf = rag.score_speaker_probability(baseline_text, target_speaker)
        base_scores.append(0.5 * base_nn + 0.5 * base_clf)

        retrieved = rag.retrieve(test_turn.text, top_k=2)
        best_cand = retrieved[0][0].text if retrieved else baseline_text
        rag_nn = max(0.0, nn_reranker.neural_similarity(best_cand, target_train))
        rag_clf = rag.score_speaker_probability(best_cand, target_speaker)
        rag_scores.append(0.5 * rag_nn + 0.5 * rag_clf)

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    base_pct = round((sum(base_scores) / len(base_scores)) * 100, 1)
    rag_pct = round((sum(rag_scores) / len(rag_scores)) * 100, 1)

    return {
        "test_turns": len(held_out),
        "baseline_pct": base_pct,
        "ml_rag_pct": rag_pct,
        "gain_pct": round(rag_pct - base_pct, 1),
        "torch_loss": train_stats.get("final_loss", 0.0),
        "latency_ms": latency_ms,
    }
