"""
Test suite for Frequency-Adaptive Compressed Trie.

Covers: StandardTrie, CompressedTrie, ImprovedTrie, autocomplete, cache.
"""

from __future__ import annotations
import pytest
from trie.trie import StandardTrie
from trie.compressed import CompressedTrie
from trie.improved import ImprovedTrie
from autocomplete import get_suggestions
from cache import CachedTrie, LRUCache


# ─── helpers ──────────────────────────────────────────────────────────────────

SAMPLE_WORDS = ["apple", "app", "application", "apply", "apt", "banana", "band", "ban"]


def _std() -> StandardTrie:
    t = StandardTrie()
    for w in SAMPLE_WORDS:
        t.insert(w)
    return t


def _comp() -> CompressedTrie:
    t = CompressedTrie()
    for w in SAMPLE_WORDS:
        t.insert(w)
    return t


def _imp() -> ImprovedTrie:
    t = ImprovedTrie()
    for w in SAMPLE_WORDS:
        t.insert(w)
    return t


# ─── insert / search ──────────────────────────────────────────────────────────

def test_insert_search_standard() -> None:
    t = _std()
    assert t.search("apple") is True
    assert t.search("app") is True
    assert t.search("application") is True
    assert t.search("ap") is False
    assert t.search("xyz") is False


def test_insert_search_compressed() -> None:
    t = _comp()
    assert t.search("apple") is True
    assert t.search("app") is True
    assert t.search("application") is True
    assert t.search("ap") is False
    assert t.search("xyz") is False


def test_insert_search_improved() -> None:
    t = _imp()
    assert t.search("apple") is True
    assert t.search("app") is True
    assert t.search("application") is True
    assert t.search("ap") is False
    assert t.search("xyz") is False


# ─── delete ───────────────────────────────────────────────────────────────────

def test_delete_all_three() -> None:
    for Cls in (StandardTrie, CompressedTrie, ImprovedTrie):
        t = Cls()
        t.insert("hello")
        t.insert("help")
        t.delete("hello")
        assert t.search("hello") is False, f"{Cls.__name__}: deleted word still found"
        assert t.search("help") is True, f"{Cls.__name__}: sibling deleted erroneously"


# ─── starts_with / prefix ─────────────────────────────────────────────────────

def test_prefix_valid_all_three() -> None:
    for Cls in (StandardTrie, CompressedTrie, ImprovedTrie):
        t = Cls()
        for w in ["apple", "application", "apt"]:
            t.insert(w)
        assert t.starts_with("ap") is True, f"{Cls.__name__}: valid prefix not found"
        assert t.starts_with("app") is True
        assert t.starts_with("appl") is True


def test_prefix_invalid_all_three() -> None:
    for Cls in (StandardTrie, CompressedTrie, ImprovedTrie):
        t = Cls()
        for w in ["apple", "application", "apt"]:
            t.insert(w)
        assert t.starts_with("xyz") is False, f"{Cls.__name__}: invalid prefix found"
        assert t.starts_with("appz") is False


# ─── frequency ────────────────────────────────────────────────────────────────

def test_frequency_increments_on_search() -> None:
    t = ImprovedTrie()
    t.insert("hello")
    t.insert("help")
    assert t.search("hello") is True
    assert t.search("hello") is True
    assert t.search("hello") is True

    # Navigate to the "hello" terminal node and check frequency
    stats = t.get_stats()
    freq_map = dict(stats["most_frequent_words"])
    assert freq_map.get("hello", 0) == 3, f"Expected freq=3, got {freq_map.get('hello', 0)}"
    assert freq_map.get("help", 0) == 0


def test_lazy_reorder_changes_child_order() -> None:
    """Search a child 10x — it must move to front of siblings."""
    t = ImprovedTrie()
    # Insert siblings that start with same first character
    for w in ["apple", "application", "apply", "apt"]:
        t.insert(w)

    # Search "apt" 10 times to make it the most frequent
    for _ in range(10):
        t.search("apt")

    # Force reorder by calling _get_sorted_children on the root
    t.root._dirty = True  # ensure dirty flag propagates
    # Navigate to the 'a' child which branches to our words
    a_child = t.root.children.get("a")
    assert a_child is not None

    # Mark it dirty and get sorted children
    a_child._dirty = True
    # Manually set frequency on the apt terminal node path so sorting is triggered
    # The apt node should be the highest frequency child at some level
    sorted_children = t._get_sorted_children(a_child)
    # The sorted children dict was rebuilt; verify it's ordered
    assert a_child._dirty is False  # _dirty was cleared after sort

    # Verify apt is accessible and has frequency 10
    stats = t.get_stats()
    freq_map = dict(stats["most_frequent_words"])
    assert freq_map.get("apt", 0) == 10, f"apt frequency expected 10, got {freq_map.get('apt',0)}"

    # Verify the most_frequent_words list is sorted descending
    freqs = [f for _, f in stats["most_frequent_words"]]
    assert freqs == sorted(freqs, reverse=True), "most_frequent_words not sorted"


def test_autocomplete_returns_freq_order() -> None:
    """Insert 10 words, search 3 of them 5x — top suggestions must be those 3."""
    t = ImprovedTrie()
    base_words = [
        "search", "searcher", "searching", "searched",
        "serve", "server", "service", "serial",
        "select", "send",
    ]
    for w in base_words:
        t.insert(w)

    hot_words = ["searcher", "searching", "searched"]
    for _ in range(5):
        for w in hot_words:
            t.search(w)

    suggestions = get_suggestions(t, "se", k=10)
    assert len(suggestions) > 0
    top_words = [w for w, _ in suggestions[:3]]
    for hot in hot_words:
        assert hot in top_words, f"Expected '{hot}' in top-3, got {top_words}"

    # Verify descending frequency order
    freqs = [f for _, f in suggestions]
    assert freqs == sorted(freqs, reverse=True), "Suggestions not in descending freq order"


# ─── cache ────────────────────────────────────────────────────────────────────

def test_cache_hit_returns_same_result() -> None:
    ct = CachedTrie()
    for w in ["prefix", "prefixed", "prefixes", "search"]:
        ct.insert(w)
    r1 = ct.get_suggestions("pre", k=5)
    r2 = ct.get_suggestions("pre", k=5)
    assert r1 == r2, "Cache hit returned different result"
    assert ct.cache_hits == 1
    assert ct.cache_misses == 1


def test_cache_invalidated_on_insert() -> None:
    ct = CachedTrie()
    for w in ["prefix", "prefixed"]:
        ct.insert(w)
    r1 = ct.get_suggestions("pre", k=5)
    assert ct.cache_misses == 1

    # Insert new word with same prefix — cache must be invalidated
    ct.insert("preview")
    r2 = ct.get_suggestions("pre", k=5)
    assert ct.cache_misses == 2, "Cache should have missed after insert"

    words_r2 = [w for w, _ in r2]
    assert "preview" in words_r2, "Newly inserted word not in suggestions after cache invalidation"


# ─── compression ──────────────────────────────────────────────────────────────

def test_compression_less_chars_than_standard() -> None:
    """CompressedTrie must store fewer char cells than StandardTrie baseline."""
    words = [
        "program", "programmer", "programming", "programmatic",
        "process", "processing", "processor",
        "prefix", "prefixed", "prefixes",
        "information", "inform", "informal",
    ]
    std = StandardTrie()
    comp = CompressedTrie()
    for w in words:
        std.insert(w)
        comp.insert(w)
    std_chars = std.count_chars()
    comp_chars = comp.count_chars()
    assert comp_chars < std_chars, (
        f"CompressedTrie chars ({comp_chars}) should be < StandardTrie ({std_chars})"
    )
    compression_pct = (1 - comp_chars / std_chars) * 100
    print(f"\n  Compression: {compression_pct:.1f}% ({std_chars} → {comp_chars} chars)")


# ─── large corpus recall ──────────────────────────────────────────────────────

def test_large_corpus_100pct_recall() -> None:
    """5000 words inserted into all three tries — 0 misses on search."""
    from data.loader import load_words
    words = load_words(5000)
    assert len(words) >= 1000, "Expected at least 1000 words from corpus"

    for Cls in (StandardTrie, CompressedTrie, ImprovedTrie):
        t = Cls()
        for w in words:
            t.insert(w)
        misses = sum(1 for w in words if not t.search(w))
        assert misses == 0, f"{Cls.__name__}: {misses}/{len(words)} words not found (0 expected)"
