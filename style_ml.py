"""Scikit-learn style feature extraction, speaker classifier, and hybrid TF-IDF RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from pii import ChatTurn


@dataclass
class StyleDNA:
    turn_count: int
    avg_words: float
    lowercase_pct: int
    exclaim_rate: float
    question_rate: float
    tone_tags: List[str]
    top_tokens: List[str]


def extract_cadence_vector(text: str) -> np.ndarray:
    """9-dimensional numeric stylistic feature vector for PyTorch & Scikit-learn."""
    stripped = text.strip()
    words = stripped.split()
    word_count = max(1, len(words))
    char_count = max(1, len(stripped))
    is_lower = 1.0 if (stripped and stripped[0].islower()) else 0.0
    exclaims = stripped.count("!") / word_count
    questions = stripped.count("?") / word_count
    commas = stripped.count(",") / word_count
    avg_word_len = sum(len(w) for w in words) / word_count
    digits_ratio = sum(ch.isdigit() for ch in stripped) / char_count
    contractions = len(re.findall(r"\b\w+'\w+\b", stripped)) / word_count
    upper_words = sum(1 for w in words if len(w) > 1 and w.isupper()) / word_count

    return np.array(
        [
            min(word_count / 40.0, 1.0),
            is_lower,
            min(exclaims, 1.0),
            min(questions, 1.0),
            min(commas, 1.0),
            min(avg_word_len / 12.0, 1.0),
            digits_ratio,
            min(contractions, 1.0),
            upper_words,
        ],
        dtype=np.float32,
    )


def analyze_style_dna(turns: Sequence[ChatTurn], target_speaker: str = "") -> StyleDNA:
    """Compute interpretable stylistic statistics for the target speaker."""
    pool = [t for t in turns if not target_speaker or t.speaker.lower() == target_speaker.lower()]
    if not pool:
        pool = list(turns)
    if not pool:
        return StyleDNA(0, 0.0, 0, 0.0, 0.0, ["No data"], [])

    words_sum = sum(len(t.text.split()) for t in pool)
    lower_cnt = sum(1 for t in pool if t.text.strip() and t.text.strip()[0].islower())
    exclaim_cnt = sum(t.text.count("!") for t in pool)
    question_cnt = sum(t.text.count("?") for t in pool)

    n = len(pool)
    avg_words = round(words_sum / n, 1)
    lower_pct = round((lower_cnt / n) * 100)
    exclaim_rate = round(exclaim_cnt / n, 2)
    question_rate = round(question_cnt / n, 2)

    tags: List[str] = []
    tags.append("Punchy" if avg_words <= 12 else ("Detailed" if avg_words >= 20 else "Balanced"))
    tags.append("Lowercase" if lower_pct >= 45 else "Structured")
    if exclaim_rate >= 0.3:
        tags.append("Expressive")
    if question_rate >= 0.25:
        tags.append("Inquisitive")

    vec = TfidfVectorizer(stop_words="english", max_features=6)
    try:
        vec.fit([t.text for t in pool])
        top_tokens = list(vec.get_feature_names_out())
    except ValueError:
        top_tokens = []

    return StyleDNA(n, avg_words, lower_pct, exclaim_rate, question_rate, tags, top_tokens)


class SklearnStyleRAG:
    """Hybrid word+char TF-IDF retriever paired with a LogisticRegression style classifier."""

    def __init__(self) -> None:
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        self.classifier = LogisticRegression(max_iter=500, class_weight="balanced")
        self.target_matrix = None
        self.target_pool: List[ChatTurn] = []
        self.classifier_ready = False

    def fit(self, turns: Sequence[ChatTurn], target_speaker: str) -> Dict[str, float]:
        self.target_pool = [
            t for t in turns if not target_speaker or t.speaker.lower() == target_speaker.lower()
        ] or list(turns)

        if not self.target_pool:
            self.target_matrix = None
            self.classifier_ready = False
            return {"target_turns": 0.0, "speaker_clf_acc": 0.0}

        texts = [t.text for t in self.target_pool]
        w_mat = self.word_vec.fit_transform(texts)
        c_mat = self.char_vec.fit_transform(texts)
        self.target_matrix = np.hstack([w_mat.toarray(), c_mat.toarray()])

        speakers = [t.speaker for t in turns]
        if len(set(speakers)) >= 2 and len(turns) >= 6:
            all_w = self.word_vec.transform([t.text for t in turns]).toarray()
            all_c = self.char_vec.transform([t.text for t in turns]).toarray()
            cad = np.vstack([extract_cadence_vector(t.text) for t in turns])
            X = np.hstack([all_w, all_c, cad])
            self.classifier.fit(X, speakers)
            self.classifier_ready = True
            train_acc = float(self.classifier.score(X, speakers))
        else:
            self.classifier_ready = False
            train_acc = 0.0

        return {"target_turns": float(len(self.target_pool)), "speaker_clf_acc": round(train_acc, 3)}

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[ChatTurn, float]]:
        if not self.target_pool or self.target_matrix is None:
            return []
        qw = self.word_vec.transform([query]).toarray()
        qc = self.char_vec.transform([query]).toarray()
        q_vec = np.hstack([qw, qc])
        sims = cosine_similarity(q_vec, self.target_matrix)[0]
        ranked_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.target_pool[int(i)], round(float(sims[i]), 3)) for i in ranked_idx]

    def score_speaker_probability(self, candidate_text: str, target_speaker: str) -> float:
        if not self.classifier_ready:
            return 0.5
        w = self.word_vec.transform([candidate_text]).toarray()
        c = self.char_vec.transform([candidate_text]).toarray()
        cad = extract_cadence_vector(candidate_text).reshape(1, -1)
        probs = self.classifier.predict_proba(np.hstack([w, c, cad]))[0]
        classes = list(self.classifier.classes_)
        for idx, cls in enumerate(classes):
            if cls.lower() == target_speaker.lower():
                return round(float(probs[idx]), 3)
        return round(float(np.max(probs)), 3)
