"""PyTorch neural StyleEncoder & CosineEmbeddingLoss reranker."""

from __future__ import annotations

import hashlib
import random
import threading
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pii import ChatTurn
from style_ml import extract_cadence_vector


def _hashed_char_ngrams(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic character-trigram hashing vector for PyTorch input."""
    vec = np.zeros(dim, dtype=np.float32)
    norm_txt = f" {text.lower().strip()} "
    for i in range(max(0, len(norm_txt) - 2)):
        trigram = norm_txt[i : i + 3].encode("utf-8")
        bucket = int.from_bytes(hashlib.blake2b(trigram, digest_size=4).digest(), "little") % dim
        vec[bucket] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def featurize_for_torch(text: str) -> torch.Tensor:
    cadence = extract_cadence_vector(text)
    char_vec = _hashed_char_ngrams(text, dim=128)
    return torch.from_numpy(np.concatenate([cadence, char_vec], axis=0))


class StyleEncoderNet(nn.Module):
    """Deep neural encoder projecting cadence + character features into a 32-D style space."""

    def __init__(self, in_dim: int = 137, hidden_dim: int = 96, emb_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


class PyTorchStyleReranker:
    """Contrastive PyTorch trainer & neural similarity scorer across chat turns."""

    def __init__(self, seed: int = 42) -> None:
        torch.manual_seed(seed)
        random.seed(seed)
        self._lock = threading.Lock()
        self.model = StyleEncoderNet()
        self.trained = False
        self.loss_history: List[float] = []

    def train_contrastive(self, turns: Sequence[ChatTurn], epochs: int = 35, lr: float = 3e-3) -> Dict[str, float]:
        with self._lock:
            return self._train_contrastive_locked(turns, epochs=epochs, lr=lr)

    def _train_contrastive_locked(self, turns: Sequence[ChatTurn], epochs: int = 35, lr: float = 3e-3) -> Dict[str, float]:
        if len(turns) < 4:
            self.trained = False
            self.loss_history = []
            return {"final_loss": 0.0, "pairs": 0}

        by_speaker: Dict[str, List[torch.Tensor]] = {}
        for t in turns:
            by_speaker.setdefault(t.speaker.lower(), []).append(featurize_for_torch(t.text))

        pairs: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
        speakers = list(by_speaker.keys())
        for vecs in by_speaker.values():
            for i in range(len(vecs)):
                for j in range(i + 1, min(len(vecs), i + 10)):
                    pairs.append((vecs[i], vecs[j], 1.0))

        if len(speakers) >= 2:
            for s1 in speakers:
                for s2 in speakers:
                    if s1 >= s2:
                        continue
                    for v1 in by_speaker[s1][:10]:
                        for v2 in by_speaker[s2][:10]:
                            pairs.append((v1, v2, -1.0))

        if not pairs:
            return {"final_loss": 0.0, "pairs": 0}

        self.model = StyleEncoderNet()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.CosineEmbeddingLoss(margin=0.25)
        self.model.train()
        self.loss_history.clear()

        x1_batch = torch.stack([p[0] for p in pairs])
        x2_batch = torch.stack([p[1] for p in pairs])
        y_batch = torch.tensor([p[2] for p in pairs], dtype=torch.float32)

        for _ in range(epochs):
            optimizer.zero_grad()
            loss = criterion(self.model(x1_batch), self.model(x2_batch), y_batch)
            loss.backward()
            optimizer.step()
            self.loss_history.append(round(float(loss.item()), 4))

        self.model.eval()
        self.trained = True
        return {"final_loss": self.loss_history[-1], "pairs": len(pairs)}

    @torch.no_grad()
    def neural_similarity(self, candidate_text: str, reference_turns: Sequence[ChatTurn]) -> float:
        if not reference_turns:
            return 0.0
        with self._lock:
            self.model.eval()
            cand_emb = self.model(featurize_for_torch(candidate_text).unsqueeze(0))
            ref_batch = torch.stack([featurize_for_torch(t.text) for t in reference_turns])
            sims = torch.matmul(self.model(ref_batch), cand_emb.squeeze(0))
            return round(float(torch.mean(torch.topk(sims, k=min(3, len(sims))).values).item()), 3)
