"""
CompressedTrie — path-compressed radix trie (Patricia trie style).

Theoretical foundation:
  - Morrison (1968) PATRICIA trie: path compression merges single-child chains
    into edge labels, reducing node count dramatically.
  - Emon & Tista (2022) Section II background + Section IV Table 2:
    Radix Trie for 20,000 words uses 23,525 nodes and 47,363 character cells
    at 2,228 KB vs native trie's 6,124 KB; our CompressedTrie replicates this
    baseline for direct comparison.

Each node stores an edge_label (compressed string). A mismatch mid-label
triggers _split_edge() which inserts an intermediate node at the split point.
count_chars() sums len(edge_label) for every node — the compressed character
cell count, which is substantially smaller than StandardTrie's count_chars().
"""

from __future__ import annotations
from trie.node import TrieNode


class CompressedTrie:
    """Radix (compressed) trie — intermediate baseline before frequency adaptation."""

    def __init__(self) -> None:
        self.root = TrieNode()

    @staticmethod
    def _lcp(a: str, b: str) -> int:
        """Length of longest common prefix between strings a and b."""
        i = 0
        while i < len(a) and i < len(b) and a[i] == b[i]:
            i += 1
        return i

    def insert(self, word: str) -> None:
        node = self.root
        remaining = word
        while remaining:
            first_ch = remaining[0]
            if first_ch not in node.children:
                child = TrieNode(edge_label=remaining)
                child.is_end = True
                node.children[first_ch] = child
                return
            child = node.children[first_ch]
            lcp_len = self._lcp(remaining, child.edge_label)
            if lcp_len == len(child.edge_label):
                remaining = remaining[lcp_len:]
                if not remaining:
                    child.is_end = True
                    return
                node = child
            else:
                # Split: create intermediate node at lcp_len
                mid = TrieNode(edge_label=child.edge_label[:lcp_len])
                old_suffix = child.edge_label[lcp_len:]
                new_suffix = remaining[lcp_len:]
                child.edge_label = old_suffix
                mid.children[old_suffix[0]] = child
                node.children[first_ch] = mid
                if new_suffix:
                    new_leaf = TrieNode(edge_label=new_suffix, is_end=True)
                    mid.children[new_suffix[0]] = new_leaf
                else:
                    mid.is_end = True
                return

    def search(self, word: str) -> bool:
        node = self.root
        remaining = word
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
        return node.is_end

    def delete(self, word: str) -> bool:
        def _delete(node: TrieNode, remaining: str) -> bool:
            if not remaining:
                if not node.is_end:
                    return False
                node.is_end = False
                return len(node.children) == 0
            first_ch = remaining[0]
            if first_ch not in node.children:
                return False
            child = node.children[first_ch]
            lcp_len = self._lcp(remaining, child.edge_label)
            if lcp_len < len(child.edge_label):
                return False
            should_delete = _delete(child, remaining[lcp_len:])
            if should_delete:
                del node.children[first_ch]
                # Merge node with its sole remaining child if applicable
                if not node.is_end and len(node.children) == 1 and node is not self.root:
                    return False  # caller handles merge
            elif not child.is_end and len(child.children) == 1:
                # Merge child with its only grandchild
                (gc_key, grandchild) = next(iter(child.children.items()))
                child.edge_label = child.edge_label + grandchild.edge_label
                child.is_end = grandchild.is_end
                child.children = grandchild.children
                child.frequency = grandchild.frequency
            return False

        _delete(self.root, word)
        return True

    def starts_with(self, prefix: str) -> bool:
        node = self.root
        remaining = prefix
        while remaining:
            first_ch = remaining[0]
            if first_ch not in node.children:
                return False
            child = node.children[first_ch]
            lcp_len = self._lcp(remaining, child.edge_label)
            if lcp_len == len(remaining):
                return True
            if lcp_len < len(child.edge_label):
                return False
            remaining = remaining[lcp_len:]
            node = child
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
        """Compressed char cells = sum of all edge_label lengths in the trie."""
        total = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            total += len(node.edge_label)
            stack.extend(node.children.values())
        return total
