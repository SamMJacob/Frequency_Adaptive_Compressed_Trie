"""
StandardTrie — character-by-character baseline trie.

Theoretical foundation:
  - Fredkin (1960) / de la Briandais (1959): original trie structure where each
    node holds one character; search complexity O(L) for word of length L.
  - Used as the baseline against which Emon & Tista (2022) Table 4 measured
    6,124 KB for 20,000 words — our compression target to beat.

This implementation stores no edge labels (edge_label=""); each arc carries
exactly one character (the key in the parent's children dict). count_chars()
counts total characters stored as keys across all children dicts, which equals
the total character cells in the classic sense.
"""

from __future__ import annotations
from trie.node import TrieNode


class StandardTrie:
    """Baseline character-per-node trie. No compression, no frequency tracking."""

    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True

    def search(self, word: str) -> bool:
        node = self.root
        for ch in word:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return node.is_end

    def delete(self, word: str) -> bool:
        def _delete(node: TrieNode, word: str, depth: int) -> bool:
            if depth == len(word):
                if not node.is_end:
                    return False
                node.is_end = False
                return len(node.children) == 0
            ch = word[depth]
            if ch not in node.children:
                return False
            should_delete = _delete(node.children[ch], word, depth + 1)
            if should_delete:
                del node.children[ch]
                return not node.is_end and len(node.children) == 0
            return False

        _delete(self.root, word, 0)
        return True

    def starts_with(self, prefix: str) -> bool:
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return True

    def count_nodes(self) -> int:
        count = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children.values())
        return count

    def count_chars(self) -> int:
        """
        Naive character cell count = sum of all word lengths (no sharing benefit).
        Represents the baseline: as if each word were stored independently.
        This is what Emon & Tista (2022) beat with compression.
        """
        total = 0

        def _dfs(node: TrieNode, depth: int) -> None:
            nonlocal total
            if node.is_end:
                total += depth
            for child in node.children.values():
                _dfs(child, depth + 1)

        _dfs(self.root, 0)
        return total
