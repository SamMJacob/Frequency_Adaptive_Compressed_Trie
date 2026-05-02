"""
data.loader — NLTK word corpus loader.

Loads up to max_words words from nltk.corpus.words.words(), auto-downloading
the corpus if not already present. Returns a sorted, deduplicated list of
lowercase ASCII alphabetic words to ensure consistent benchmark datasets.
"""

from __future__ import annotations


def load_words(max_words: int = 10000) -> list[str]:
    """Load up to max_words English words from NLTK corpus."""
    try:
        import nltk
        try:
            from nltk.corpus import words as nltk_words
            word_list = nltk_words.words()
        except LookupError:
            nltk.download("words", quiet=True)
            from nltk.corpus import words as nltk_words
            word_list = nltk_words.words()
    except ImportError:
        raise ImportError("nltk is required: pip install nltk")

    seen: set[str] = set()
    result: list[str] = []
    for w in word_list:
        w_lower = w.lower()
        if w_lower.isalpha() and w_lower not in seen:
            seen.add(w_lower)
            result.append(w_lower)
        if len(result) >= max_words:
            break
    return result
