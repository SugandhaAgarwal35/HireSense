"""
SemantiHire – Similarity Engine
================================
Computes cosine similarity between resume and job description
vectors across all three embedding approaches, then combines
scores with configurable weights.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from utils.embeddings import (
    get_tfidf_for_pair,
    get_word2vec_embedding,
    get_transformer_embedding,
)


# ==================================================================
# Core similarity functions
# ==================================================================

def cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Returns:
        Float in [0, 1] (clamped).
    """
    # Reshape for sklearn (expects 2-D)
    a = np.array(vec_a).reshape(1, -1)
    b = np.array(vec_b).reshape(1, -1)
    score = cosine_similarity(a, b)[0][0]
    return float(max(0.0, min(1.0, score)))


# ==================================================================
# Per-method similarity
# ==================================================================

def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """
    TF-IDF baseline similarity.

    Both texts are vectorized together so they share the same vocabulary.
    """
    vec_a, vec_b, _ = get_tfidf_for_pair(resume_text, jd_text)
    score = cosine_similarity(vec_a, vec_b)[0][0]
    return float(max(0.0, min(1.0, score)))


def compute_word2vec_similarity(resume_text: str, jd_text: str) -> float:
    """
    Word2Vec (GloVe) similarity using averaged word vectors.
    """
    vec_a = get_word2vec_embedding(resume_text)
    vec_b = get_word2vec_embedding(jd_text)
    return cosine_sim(vec_a, vec_b)


def compute_transformer_similarity(resume_text: str, jd_text: str) -> float:
    """
    Sentence Transformer similarity (best quality, contextual).
    """
    vec_a = get_transformer_embedding(resume_text)
    vec_b = get_transformer_embedding(jd_text)
    return cosine_sim(vec_a, vec_b)


# ==================================================================
# Combined scoring
# ==================================================================

def compute_all_scores(resume_text: str, jd_text: str) -> dict:
    """
    Compute similarity using all three methods.

    Returns:
        dict with keys: tfidf, word2vec, transformer
    """
    return {
        "tfidf": compute_tfidf_similarity(resume_text, jd_text),
        "word2vec": compute_word2vec_similarity(resume_text, jd_text),
        "transformer": compute_transformer_similarity(resume_text, jd_text),
    }


def compute_combined_score(
    scores: dict,
    weights: dict | None = None,
) -> float:
    """
    Weighted combination of individual similarity scores.

    Args:
        scores: dict with keys tfidf, word2vec, transformer
        weights: dict with the same keys (must sum to 1.0).
                 Defaults to 0.2 / 0.3 / 0.5.

    Returns:
        Combined score in [0, 1].
    """
    if weights is None:
        weights = {"tfidf": 0.20, "word2vec": 0.30, "transformer": 0.50}

    combined = sum(scores[k] * weights[k] for k in weights)
    return float(max(0.0, min(1.0, combined)))


def rank_resumes(
    resume_texts: list[tuple[int, str]],
    jd_text: str,
) -> list[dict]:
    """
    Rank multiple resumes against a single job description.

    Args:
        resume_texts: List of (resume_id, processed_text) tuples.
        jd_text: Preprocessed job description text.

    Returns:
        List of dicts sorted by combined_score descending:
        [
            {
                "resume_id": int,
                "tfidf": float,
                "word2vec": float,
                "transformer": float,
                "combined": float,
            },
            ...
        ]
    """
    results = []
    for resume_id, resume_text in resume_texts:
        scores = compute_all_scores(resume_text, jd_text)
        combined = compute_combined_score(scores)
        results.append({
            "resume_id": resume_id,
            "tfidf": scores["tfidf"],
            "word2vec": scores["word2vec"],
            "transformer": scores["transformer"],
            "combined": combined,
        })

    # Sort by combined score (highest first)
    results.sort(key=lambda r: r["combined"], reverse=True)
    return results
