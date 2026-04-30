"""
SemantiHire – Embedding Generators
===================================
Three approaches for converting text to numerical vectors:

1. TF-IDF  (baseline, sparse)         – scikit-learn
2. Word2Vec (word-level, averaged)     – Gensim pretrained GloVe
3. Sentence Transformers (contextual)  – HuggingFace all-MiniLM-L6-v2
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ------------------------------------------------------------------
# Lazy-loaded singletons to avoid reloading heavy models
# ------------------------------------------------------------------
_sentence_model = None
_word2vec_model = None


# ==================================================================
# 1. TF-IDF
# ==================================================================

def get_tfidf_vectors(texts: list[str]):
    """
    Compute TF-IDF vectors for a list of preprocessed texts.

    Args:
        texts: List of preprocessed text strings.

    Returns:
        (tfidf_matrix, vectorizer) – sparse matrix and fitted vectorizer.
    """
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),   # Unigrams + bigrams
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    return tfidf_matrix, vectorizer


def get_tfidf_for_pair(text_a: str, text_b: str):
    """
    Get TF-IDF vectors for exactly two documents (resume vs JD).

    Returns:
        (vec_a, vec_b, vectorizer)
    """
    matrix, vectorizer = get_tfidf_vectors([text_a, text_b])
    return matrix[0], matrix[1], vectorizer


# ==================================================================
# 2. Word2Vec (GloVe pretrained)
# ==================================================================

def _load_word2vec():
    """Load pretrained GloVe model via gensim (singleton)."""
    global _word2vec_model
    if _word2vec_model is None:
        import gensim.downloader as api
        print("[Embeddings] Loading GloVe word vectors (glove-wiki-gigaword-50)...")
        _word2vec_model = api.load("glove-wiki-gigaword-50")
        print("[Embeddings] GloVe model loaded.")
    return _word2vec_model


def get_word2vec_embedding(text: str) -> np.ndarray:
    """
    Create a document embedding by averaging word vectors.

    Words not found in the pretrained vocabulary are skipped.

    Args:
        text: Preprocessed text string.

    Returns:
        1-D numpy array (50 dimensions for glove-wiki-gigaword-50).
    """
    model = _load_word2vec()
    words = text.split()
    word_vectors = [model[w] for w in words if w in model]

    if not word_vectors:
        return np.zeros(model.vector_size)

    return np.mean(word_vectors, axis=0)


# ==================================================================
# 3. Sentence Transformers
# ==================================================================

def _load_sentence_model():
    """Load Sentence Transformer model (singleton)."""
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        print("[Embeddings] Loading Sentence Transformer (all-MiniLM-L6-v2)...")
        _sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[Embeddings] Sentence Transformer loaded.")
    return _sentence_model


def get_transformer_embedding(text: str) -> np.ndarray:
    """
    Encode text into a 384-dimensional dense embedding using a
    Sentence Transformer.

    Args:
        text: Raw or preprocessed text.

    Returns:
        1-D numpy array (384 dimensions).
    """
    model = _load_sentence_model()
    return model.encode(text, show_progress_bar=False)
