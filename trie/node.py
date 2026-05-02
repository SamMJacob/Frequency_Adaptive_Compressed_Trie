"""
TrieNode — shared node structure for all trie variants.

Design references:
  - Emon & Tista (2022) Section III: "Proposed Trie" — nodes carry edge labels
    (compressed strings) to implement path compression; emptiness property reduces
    character cell count from 47,363 to 33 for 20,000 English words.
  - Leis et al. (2013) ART Node design (IEEE ICDE): adaptive node uses a compact
    dict (analogous to ART's Node4/16/48/256 auto-sizing) for O(1) average-case
    child lookup without explicit node-type management overhead.

The _dirty flag enables the lazy reordering strategy that is the core novel
contribution: children are resorted by frequency only when _dirty is set,
amortizing reordering cost over many queries.
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class TrieNode:
    """Single node in the trie, shared by Standard, Compressed, and Improved variants."""

    children: dict[str, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    frequency: int = 0
    edge_label: str = ""
    _dirty: bool = False
    max_subtree_freq: int = 0   # max frequency in any descendant terminal node
