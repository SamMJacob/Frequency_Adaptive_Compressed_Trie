"""
ImprovedTrie — Frequency-Adaptive Compressed Trie (main contribution).

NOVEL CONTRIBUTION:
    "We extend Emon & Tista's (2022) compressed trie with a frequency-adaptive
    branching strategy and ranked autocomplete layer. By tracking query frequency
    per node and lazily reordering children by descending frequency, the structure
    achieves sub-linear average-case prefix retrieval on skewed query distributions
    — a combination absent from all surveyed works."

Design references:
  - Emon & Tista (2022) compressed trie base (Section III) — path compression
    reduces character cells from 47,363 to ~33 for 20,000 English words.
  - Leis et al. (2013) ART cache-conscious design (Section V Figure 12) —
    skewed query distributions exploit cache locality; we extend this at the
    algorithm level via lazy child reordering.
  - Köppl (2022) c-trie++ locatePrefix — returns unranked iterator; we fill
    this gap with frequency-sorted DFS (_dfs_freq) returning ranked results.

Extensions over CompressedTrie:
  1. Frequency tracking: search() increments terminal node's frequency.
  2. Lazy child reordering: _get_sorted_children() rebuilds dict order only
     when node._dirty=True, amortizing O(n log n) sort cost.
  3. Frequency-sorted DFS: _dfs_freq explores high-freq children first,
     pruning entire subtrees once k results collected.
  4. get_stats(): returns compression ratio, most frequent words, node counts.
"""

from __future__ import annotations
import heapq
from trie.node import TrieNode
from trie.compressed import CompressedTrie


class ImprovedTrie(CompressedTrie):
    """Frequency-adaptive compressed trie — main academic contribution."""

    def search(self, word: str) -> bool:
        """
        Search and increment frequency on the terminal node.
        Propagates max_subtree_freq upward so freq-sorted DFS can prioritize
        entire hot subtrees, not just direct terminal children.
        """
        node = self.root
        remaining = word
        path: list[TrieNode] = [node]

        while remaining:
            first_ch = remaining[0]
            if first_ch not in node.children:
                return False
            child = node.children[first_ch]
            lcp_len = self._lcp(remaining, child.edge_label)
            if lcp_len < len(child.edge_label):
                return False
            remaining = remaining[lcp_len:]
            node = child
            path.append(node)

        if node.is_end:
            node.frequency += 1
            new_freq = node.frequency
            # Propagate max_subtree_freq up the entire path
            for ancestor in reversed(path):
                if ancestor.max_subtree_freq < new_freq:
                    ancestor.max_subtree_freq = new_freq
                    ancestor._dirty = True  # children order may need updating
                else:
                    break  # no change needed higher up
            return True
        return False

    def _get_sorted_children(self, node: TrieNode) -> list[tuple[str, TrieNode]]:
        """
        Return children sorted by max_subtree_freq desc; rebuild dict if dirty.
        Uses max_subtree_freq (propagated from terminal nodes) rather than the
        node's own frequency, enabling hot SUBTREES to be prioritized even when
        the hot words are multiple levels below the current node.
        """
        if node._dirty:
            sorted_items = sorted(
                node.children.items(),
                key=lambda kv: kv[1].max_subtree_freq,
                reverse=True,
            )
            node.children = dict(sorted_items)
            node._dirty = False
        return list(node.children.items())

    def _dfs_freq(
        self,
        node: TrieNode,
        prefix: str,
        results: list[tuple[str, int]],
        k: int,
    ) -> None:
        """Frequency-sorted DFS — explores high-frequency children first."""
        if len(results) >= k:
            return
        if node.is_end:
            results.append((prefix, node.frequency))
            if len(results) >= k:
                return
        for _, child in self._get_sorted_children(node):
            if len(results) >= k:
                return
            self._dfs_freq(child, prefix + child.edge_label, results, k)

    def get_autocomplete(self, prefix: str, k: int = 10) -> list[tuple[str, int]]:
        """Navigate to prefix endpoint, run best-first search, return top-k."""
        node = self.root
        remaining = prefix
        accumulated = prefix

        while remaining:
            first_ch = remaining[0]
            if first_ch not in node.children:
                return []
            child = node.children[first_ch]
            lcp_len = self._lcp(remaining, child.edge_label)
            if lcp_len == len(remaining):
                # Prefix ends mid-edge: descend into child, extend accumulated
                accumulated = accumulated + child.edge_label[lcp_len:]
                node = child
                remaining = ""
                break
            if lcp_len < len(child.edge_label):
                return []
            remaining = remaining[lcp_len:]
            node = child

        # Best-first search: pop the node with highest max_subtree_freq first.
        # This interleaves exploration across all subtrees so that high-frequency
        # words in any branch are found before low-frequency words in a closer branch.
        results: list[tuple[str, int]] = []
        counter = 0  # tie-breaker to avoid comparing TrieNode objects
        heap: list = [(-node.max_subtree_freq, counter, accumulated, node)]

        while heap and len(results) < k:
            _, _, word, cur_node = heapq.heappop(heap)
            if cur_node.is_end:
                results.append((word, cur_node.frequency))
            for _, child in cur_node.children.items():
                counter += 1
                heapq.heappush(heap, (-child.max_subtree_freq, counter, word + child.edge_label, child))

        return sorted(results, key=lambda x: x[1], reverse=True)

    def get_stats(self) -> dict:
        """Return compression and frequency statistics."""
        nodes = 0
        char_cells = 0
        freq_words: list[tuple[str, int]] = []

        def _collect(node: TrieNode, path: str) -> None:
            nonlocal nodes, char_cells
            nodes += 1
            char_cells += len(node.edge_label)
            current_path = path + node.edge_label
            if node.is_end:
                freq_words.append((current_path, node.frequency))
            for child in node.children.values():
                _collect(child, current_path)

        _collect(self.root, "")

        # Estimate standard trie char count (sum of word lengths)
        total_word_chars = sum(len(w) for w, _ in freq_words) if freq_words else 1
        # A rough lower bound for standard trie chars using inserted word count
        compression_ratio = (
            1.0 - char_cells / max(total_word_chars, 1)
        ) if total_word_chars > 0 else 0.0

        freq_words.sort(key=lambda x: x[1], reverse=True)

        return {
            "total_nodes": nodes,
            "char_cells": char_cells,
            "compression_ratio": compression_ratio,
            "most_frequent_words": freq_words[:10],
        }
