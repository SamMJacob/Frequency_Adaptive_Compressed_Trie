"""
Frequency-Adaptive Compressed Trie — trie package.

Exports StandardTrie, CompressedTrie, ImprovedTrie, and TrieNode.

Novel contribution:
    "We extend Emon & Tista's (2022) compressed trie with a frequency-adaptive
    branching strategy and ranked autocomplete layer. By tracking query frequency
    per node and lazily reordering children by descending frequency, the structure
    achieves sub-linear average-case prefix retrieval on skewed query distributions
    — a combination absent from all surveyed works."
"""

from trie.node import TrieNode
from trie.trie import StandardTrie
from trie.compressed import CompressedTrie
from trie.improved import ImprovedTrie

__all__ = ["TrieNode", "StandardTrie", "CompressedTrie", "ImprovedTrie"]
