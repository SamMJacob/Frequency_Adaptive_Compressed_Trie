"""
cache — LRU prefix cache and CachedTrie wrapper.

Design inspired by:
  Leis et al. (2013) ART cache-conscious design (Section V Figure 12):
  skewed query distributions dramatically reduce cache misses. An explicit
  LRU cache extends this principle to the application layer — hot prefixes
  are served in O(1) without any trie traversal.

LRUCache uses collections.OrderedDict with move_to_end() for O(1) get/put.
CachedTrie wraps ImprovedTrie, tracking cache_hits and cache_misses.
invalidate_prefix() removes all cached keys starting with a given prefix,
keeping the cache consistent after inserts.
"""

from __future__ import annotations
from collections import OrderedDict
from trie.improved import ImprovedTrie
from autocomplete import get_suggestions


class LRUCache:
    """Least-recently-used cache backed by collections.OrderedDict."""

    def __init__(self, maxsize: int = 128) -> None:
        self.maxsize = maxsize
        self._cache: OrderedDict[str, list] = OrderedDict()

    def get(self, key: str) -> list | None:
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key]

    def put(self, key: str, value: list) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = value
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)

    def invalidate_prefix(self, prefix: str) -> None:
        """Remove all cached entries whose key starts with prefix."""
        stale = [k for k in self._cache if k.startswith(prefix)]
        for k in stale:
            del self._cache[k]

    def __len__(self) -> int:
        return len(self._cache)


class CachedTrie:
    """ImprovedTrie wrapped with an LRU prefix cache."""

    def __init__(self, maxsize: int = 128) -> None:
        self._trie = ImprovedTrie()
        self._cache = LRUCache(maxsize=maxsize)
        self.cache_hits = 0
        self.cache_misses = 0

    def insert(self, word: str) -> None:
        self._trie.insert(word)
        self._cache.invalidate_prefix(word[:1] if word else "")

    def search(self, word: str) -> bool:
        return self._trie.search(word)

    def get_suggestions(self, prefix: str, k: int = 10) -> list[tuple[str, int]]:
        cached = self._cache.get(prefix)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        result = get_suggestions(self._trie, prefix, k)
        self._cache.put(prefix, result)
        return result

    def get_stats(self) -> dict:
        return self._trie.get_stats()

    @property
    def trie(self) -> ImprovedTrie:
        return self._trie
