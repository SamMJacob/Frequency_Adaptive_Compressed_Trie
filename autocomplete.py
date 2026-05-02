"""
autocomplete — ranked prefix suggestion using ImprovedTrie's frequency-sorted DFS.

Fills the gap identified in all three surveyed papers:
  - Emon & Tista (2022): no autocomplete layer
  - Leis et al. (2013): supports prefix lookup but no ranked suggestions
  - Köppl (2022): locatePrefix returns unranked iterator

This module provides the public API for getting top-k suggestions by frequency.
"""

from __future__ import annotations
from trie.improved import ImprovedTrie


def get_suggestions(
    trie: ImprovedTrie,
    prefix: str,
    k: int = 10,
) -> list[tuple[str, int]]:
    """
    Return up to k autocomplete suggestions for prefix, ranked by frequency.

    Navigates to the prefix endpoint in the trie, then runs _dfs_freq which
    explores children in descending frequency order (lazy-reordered), pruning
    entire subtrees once k results are collected.

    Returns [] if prefix is not found in the trie.
    """
    return trie.get_autocomplete(prefix, k)
