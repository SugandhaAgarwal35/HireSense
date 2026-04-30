"""
SemantiHire – Explainability Module
=====================================
Generates human-readable explanations of why a resume matched
a job description, including:

  • Score breakdown (TF-IDF / Word2Vec / Transformer)
  • Top contributing TF-IDF terms
  • Skill overlap analysis
  • Missing skills
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from utils.skills import find_matching_skills, get_missing_skills, compute_skill_coverage


def get_tfidf_top_terms(resume_text: str, jd_text: str, n: int = 15) -> list[dict]:
    """
    Find the top-N TF-IDF terms that contribute most to the similarity
    between resume and job description.

    Returns:
        List of dicts: [{"term": str, "resume_score": float, "jd_score": float}, ...]
    """
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    feature_names = vectorizer.get_feature_names_out()

    # Get TF-IDF scores as dense arrays
    resume_scores = np.asarray(matrix[0].todense()).flatten()
    jd_scores = np.asarray(matrix[1].todense()).flatten()

    # Combined importance: product of resume & JD scores (both must be non-zero)
    combined = resume_scores * jd_scores

    # Get top-N indices
    top_indices = combined.argsort()[-n:][::-1]

    results = []
    for idx in top_indices:
        if combined[idx] > 0:
            results.append({
                "term": feature_names[idx],
                "resume_score": round(float(resume_scores[idx]), 4),
                "jd_score": round(float(jd_scores[idx]), 4),
                "combined": round(float(combined[idx]), 4),
            })

    return results


def generate_explanation(
    resume_text: str,
    jd_text: str,
    scores: dict,
    resume_skills: list[str],
    jd_skills: list[str],
) -> dict:
    """
    Generate a full explanation of the match between a resume and a JD.

    Args:
        resume_text: Preprocessed resume text.
        jd_text: Preprocessed JD text.
        scores: dict with keys tfidf, word2vec, transformer, combined.
        resume_skills: Skills extracted from the resume.
        jd_skills: Skills extracted from the JD.

    Returns:
        dict with structured explanation data:
        {
            "score_breakdown": {...},
            "top_terms": [...],
            "matching_skills": [...],
            "missing_skills": [...],
            "skill_coverage": float,
            "summary": str,
        }
    """
    # Score breakdown
    score_breakdown = {
        "tfidf": round(scores.get("tfidf", 0) * 100, 1),
        "word2vec": round(scores.get("word2vec", 0) * 100, 1),
        "transformer": round(scores.get("transformer", 0) * 100, 1),
        "combined": round(scores.get("combined", 0) * 100, 1),
    }

    # Top contributing TF-IDF terms
    top_terms = get_tfidf_top_terms(resume_text, jd_text, n=15)

    # Skill analysis
    matching = find_matching_skills(resume_skills, jd_skills)
    missing = get_missing_skills(resume_skills, jd_skills)
    coverage = compute_skill_coverage(resume_skills, jd_skills)

    # Generate human-readable summary
    combined_pct = score_breakdown["combined"]
    if combined_pct >= 80:
        strength = "excellent"
    elif combined_pct >= 60:
        strength = "strong"
    elif combined_pct >= 40:
        strength = "moderate"
    elif combined_pct >= 20:
        strength = "weak"
    else:
        strength = "very low"

    summary_parts = [
        f"This resume has a {strength} match ({combined_pct}%) with the job description.",
    ]
    if matching:
        summary_parts.append(
            f"Key matching skills: {', '.join(matching[:8])}."
        )
    if missing:
        summary_parts.append(
            f"Missing skills: {', '.join(missing[:5])}."
        )
    summary_parts.append(
        f"Skill coverage: {round(coverage * 100, 1)}% of required skills matched."
    )

    return {
        "score_breakdown": score_breakdown,
        "top_terms": top_terms,
        "matching_skills": matching,
        "missing_skills": missing,
        "skill_coverage": round(coverage * 100, 1),
        "summary": " ".join(summary_parts),
    }
