"""
main.py — Interactive Frequency-Adaptive Compressed Trie Word Lookup.

Novel contribution:
    "We extend Emon & Tista's (2022) compressed trie with a frequency-adaptive
    branching strategy and ranked autocomplete layer. By tracking query frequency
    per node and lazily reordering children by descending frequency, the structure
    achieves sub-linear average-case prefix retrieval on skewed query distributions
    — a combination absent from all surveyed works."
"""

from __future__ import annotations
import sys
import os
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cache import CachedTrie
from data.loader import load_words


def _kb(peak_bytes: int) -> float:
    return peak_bytes / 1024


def main() -> None:
    print("""
══════════════════════════════════════════════════════════════
 Frequency-Adaptive Compressed Trie — Word Lookup
 Emon & Tista (2022) · Leis et al. (2013) · Köppl (2022)
══════════════════════════════════════════════════════════════""")

    # Load words (NLTK download counted separately)
    print("Loading 10,000 words...", end="", flush=True)
    words = load_words(10000)

    tracemalloc.start()
    t0 = time.perf_counter()
    ct = CachedTrie()
    for w in words:
        ct.insert(w)
    load_ms = (time.perf_counter() - t0) * 1000
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stats = ct.get_stats()
    print(f" done in {load_ms:.0f} ms")
    print(
        f"Nodes: {stats['total_nodes']:,} | "
        f"Char cells: {stats['char_cells']:,} | "
        f"Compression: {stats['compression_ratio']:.1%} | "
        f"RAM: {_kb(peak):.1f} KB"
    )
    print("\nType a prefix for autocomplete, 'stats' for trie stats, 'quit' to exit.")

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye.")
            break

        if user_input.lower() == "stats":
            s = ct.get_stats()
            print(f"  total_nodes:         {s['total_nodes']:,}")
            print(f"  char_cells:          {s['char_cells']:,}")
            print(f"  compression_ratio:   {s['compression_ratio']:.1%}")
            print(f"  cache_hits:          {ct.cache_hits}")
            print(f"  cache_misses:        {ct.cache_misses}")
            print(f"  most_frequent_words: {s['most_frequent_words'][:5]}")
            continue

        # Autocomplete
        t_start = time.perf_counter()
        suggestions = ct.get_suggestions(user_input, k=10)
        elapsed_us = (time.perf_counter() - t_start) * 1e6
        cache_status = "HIT" if ct.cache_hits > 0 and suggestions else "MISS"

        if not suggestions:
            print(f"  (no suggestions for '{user_input}')")
        else:
            print(f"  Top-10 suggestions:")
            for rank, (word, freq) in enumerate(suggestions, 1):
                print(f"    {rank:2d}. {word:<30} (freq: {freq})")
        print(
            f"  Cache: {cache_status} | "
            f"Traversal: {elapsed_us:.1f}μs"
        )


if __name__ == "__main__":
    main()
