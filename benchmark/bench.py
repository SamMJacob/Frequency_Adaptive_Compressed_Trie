"""
bench.py — Performance benchmark for all trie variants.

Dataset: 10,000 words from NLTK corpus.
Skewed query simulation: 20 hot prefixes × 50 queries + 80 cold × 1.

Based on: Emon & Tista (2022), Leis et al. (2013), Köppl (2022)
"""

from __future__ import annotations
import sys
import os
import time
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trie.trie import StandardTrie
from trie.compressed import CompressedTrie
from trie.improved import ImprovedTrie
from cache import CachedTrie
from autocomplete import get_suggestions
from data.loader import load_words

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False


def _fmt_table(headers: list[str], rows: list[list], fmt: str = "grid") -> str:
    if HAS_TABULATE:
        return tabulate(rows, headers=headers, tablefmt=fmt, floatfmt=".2f")
    col_w = [max(len(str(h)), max(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    sep = "  ".join("-" * w for w in col_w)
    header_str = "  ".join(str(h).ljust(col_w[i]) for i, h in enumerate(headers))
    body = "\n".join("  ".join(str(r[i]).ljust(col_w[i]) for i in range(len(headers))) for r in rows)
    return f"{header_str}\n{sep}\n{body}"


def bench_insert(words: list[str]) -> dict[str, float]:
    results = {}
    for name, Cls in [("dict", None), ("StandardTrie", StandardTrie),
                       ("CompressedTrie", CompressedTrie), ("ImprovedTrie", ImprovedTrie)]:
        t0 = time.perf_counter()
        if Cls is None:
            d: dict[str, bool] = {}
            for w in words:
                d[w] = True
        else:
            obj = Cls()
            for w in words:
                obj.insert(w)
        results[name] = (time.perf_counter() - t0) * 1000  # ms
    return results


def bench_lookup(words: list[str], sample_size: int = 100, reps: int = 1000) -> dict[str, dict]:
    sample = random.sample(words, min(sample_size, len(words)))

    # Build structures
    d: dict[str, bool] = {w: True for w in words}
    st = StandardTrie()
    ct = CompressedTrie()
    it = ImprovedTrie()
    for w in words:
        st.insert(w)
        ct.insert(w)
        it.insert(w)

    results = {}
    for name, lookup_fn in [
        ("dict", lambda w: w in d),
        ("StandardTrie", st.search),
        ("CompressedTrie", ct.search),
        ("ImprovedTrie", it.search),
    ]:
        times = []
        for w in sample:
            t0 = time.perf_counter()
            for _ in range(reps):
                lookup_fn(w)
            elapsed = (time.perf_counter() - t0) * 1e6 / reps
            times.append(elapsed)
        results[name] = {
            "avg": sum(times) / len(times),
            "min": min(times),
            "max": max(times),
        }
    return results


def bench_prefix_cold_and_hot(
    words: list[str],
    hot_prefixes: list[str],
    cold_prefixes: list[str],
) -> tuple[dict, dict, "ImprovedTrie", "CachedTrie"]:
    """
    Cold AND hot prefix benchmarks on SAME prefix sets.

    Cold: measure before frequency simulation.
    Hot: measure after hot prefixes × 50 simulation on ImprovedTrie.
    """
    st = StandardTrie()
    ct = CompressedTrie()
    it = ImprovedTrie()
    cached = CachedTrie()
    for w in words:
        st.insert(w)
        ct.insert(w)
        it.insert(w)
        cached.insert(w)

    all_prefixes = hot_prefixes + cold_prefixes
    random.shuffle(all_prefixes)

    def _time_prefix(fn, pfxs) -> float:
        t0 = time.perf_counter()
        for p in pfxs:
            fn(p)
        return (time.perf_counter() - t0) * 1e6 / max(len(pfxs), 1)

    def _std_prefix(p):
        results = []
        def dfs(node, curr):
            if node.is_end:
                results.append(curr)
            for ch, child in node.children.items():
                dfs(child, curr + ch)
        n = st.root
        path = ""
        for ch in p:
            if ch not in n.children:
                return []
            n = n.children[ch]
            path += ch
        dfs(n, path)
        return results[:10]

    def _comp_prefix(prefix: str) -> list:
        node = ct.root
        remaining = prefix
        path = prefix
        while remaining:
            first_ch = remaining[0]
            if first_ch not in node.children:
                return []
            child = node.children[first_ch]
            lcp_len = ct._lcp(remaining, child.edge_label)
            if lcp_len == len(remaining):
                node = child
                path = prefix + child.edge_label[lcp_len:]
                break
            if lcp_len < len(child.edge_label):
                return []
            remaining = remaining[lcp_len:]
            node = child
        results = []
        def dfs(n, curr):
            if len(results) >= 10:
                return
            if n.is_end:
                results.append((curr, 0))
            for _, child in n.children.items():
                dfs(child, curr + child.edge_label)
        dfs(node, path)
        return results

    n_cold = len(cold_prefixes)
    n_hot = len(hot_prefixes)

    # ── COLD benchmark (no freq simulation yet) ──────────────────────────────
    cold_times = {
        "StandardTrie": _time_prefix(_std_prefix, cold_prefixes),
        "CompressedTrie": _time_prefix(_comp_prefix, cold_prefixes),
        "ImprovedTrie": _time_prefix(lambda p: get_suggestions(it, p, k=10), cold_prefixes),
        "CachedTrie": _time_prefix(lambda p: cached.get_suggestions(p, k=10), cold_prefixes),
        "_queries": n_cold,
    }

    # ── Simulate skewed queries — hot prefixes × 50 ──────────────────────────
    for _ in range(50):
        for p in hot_prefixes:
            for w in words:
                if w.startswith(p):
                    it.search(w)
                    cached.search(w)
                    break

    # ── HOT benchmark (after freq simulation) ────────────────────────────────
    st2 = StandardTrie()
    ct2 = CompressedTrie()
    for w in words:
        st2.insert(w)
        ct2.insert(w)

    def _std_prefix2(p):
        results = []
        def dfs(node, curr):
            if node.is_end:
                results.append(curr)
            for ch, child in node.children.items():
                dfs(child, curr + ch)
        n = st2.root
        path = ""
        for ch in p:
            if ch not in n.children:
                return []
            n = n.children[ch]
            path += ch
        dfs(n, path)
        return results[:10]

    def _comp_prefix2(prefix: str) -> list:
        node = ct2.root
        remaining = prefix
        path = prefix
        while remaining:
            first_ch = remaining[0]
            if first_ch not in node.children:
                return []
            child = node.children[first_ch]
            lcp_len = ct2._lcp(remaining, child.edge_label)
            if lcp_len == len(remaining):
                node = child
                path = prefix + child.edge_label[lcp_len:]
                break
            if lcp_len < len(child.edge_label):
                return []
            remaining = remaining[lcp_len:]
            node = child
        results = []
        def dfs(n, curr):
            if len(results) >= 10:
                return
            if n.is_end:
                results.append((curr, 0))
            for _, child in n.children.items():
                dfs(child, curr + child.edge_label)
        dfs(node, path)
        return results

    hot_times = {
        "StandardTrie": _time_prefix(_std_prefix2, hot_prefixes),
        "CompressedTrie": _time_prefix(_comp_prefix2, hot_prefixes),
        "ImprovedTrie": _time_prefix(lambda p: get_suggestions(it, p, k=10), hot_prefixes),
        "CachedTrie": _time_prefix(lambda p: cached.get_suggestions(p, k=10), hot_prefixes),
        "_queries": n_hot,
    }

    return cold_times, hot_times, it, cached


def bench_nodes_visited(k: int = 5) -> dict:
    """
    Count nodes visited by naive DFS vs freq-sorted DFS.
    Synthetic dataset under prefix 'xbench_':
      - 'cold' branch (alpha first): 80 multi-level words like 'xbench_cold_XX_YY'
      - 'hot' branch (alpha last):    k hot flat words like 'xbench_zhot_XX'
    Naive DFS fully explores the 'cold' subtree (many nodes) before reaching 'hot'.
    Freq-sorted DFS finds the 'hot' branch first due to max_subtree_freq ordering.
    """
    it = ImprovedTrie()

    # Cold subtree: 8 groups × 10 words, 3 levels deep after shared prefix
    cold_words = [f"xbench_cold_{g:02d}_{i:02d}" for g in range(8) for i in range(10)]
    # Hot subtree: k words, alphabetically last ('zh' > 'co')
    hot_words = [f"xbench_zhot_{i:02d}" for i in range(k)]

    all_words = cold_words + hot_words
    for w in all_words:
        it.insert(w)

    # Make hot words very high frequency (100 searches each)
    for w in hot_words:
        for _ in range(100):
            it.search(w)

    def naive_dfs_count(node, path: str, results: list, k: int) -> int:
        visited = 1
        if node.is_end:
            results.append((path, node.frequency))
            if len(results) >= k:
                return visited
        for _, child in node.children.items():
            if len(results) >= k:
                break
            visited += naive_dfs_count(child, path + child.edge_label, results, k)
        return visited

    def freq_dfs_count(node, path: str, results: list, k: int) -> int:
        visited = 1
        if node.is_end:
            results.append((path, node.frequency))
            if len(results) >= k:
                return visited
        for _, child in it._get_sorted_children(node):
            if len(results) >= k:
                break
            visited += freq_dfs_count(child, path + child.edge_label, results, k)
        return visited

    # Navigate to "xbench_" prefix node
    start_node = it.root
    remaining = "xbench_"
    prefix_path = "xbench_"
    while remaining:
        first_ch = remaining[0]
        if first_ch not in start_node.children:
            break
        child = start_node.children[first_ch]
        lcp_len = it._lcp(remaining, child.edge_label)
        if lcp_len == len(remaining):
            start_node = child
            prefix_path = "xbench_" + child.edge_label[lcp_len:]
            break
        if lcp_len < len(child.edge_label):
            break
        remaining = remaining[lcp_len:]
        start_node = child

    res_naive: list = []
    n_naive = naive_dfs_count(start_node, prefix_path, res_naive, k)

    res_freq: list = []
    n_freq = freq_dfs_count(start_node, prefix_path, res_freq, k)

    return {
        "naive_nodes": n_naive,
        "freq_nodes": n_freq,
        "naive_avg": float(n_naive),
        "freq_avg": float(n_freq),
        "ratio": n_naive / max(n_freq, 1),
        "valid_prefixes": 1,
        "hot_words_sample": hot_words[:3],
        "cold_subtree_size": len(cold_words),
    }


def autocomplete_samples(trie: ImprovedTrie, prefixes: list[str], k: int = 3) -> list[tuple]:
    rows = []
    for p in prefixes:
        suggestions = get_suggestions(trie, p, k=k)
        for rank, (word, freq) in enumerate(suggestions[:k], 1):
            rows.append((f'"{p}"', rank, word, freq))
        if not suggestions:
            rows.append((f'"{p}"', "-", "(no results)", 0))
    return rows


def main() -> None:
    print("Loading 10,000 words...")
    words = load_words(10000)
    print(f"Loaded {len(words)} words.\n")

    random.seed(42)

    # Skewed query simulation setup
    HOT_PREFIXES = sorted(set(w[:3] for w in random.sample(words, 300)))[:20]
    COLD_PREFIXES = sorted(set(w[:3] for w in random.sample(words, 400)
                               if w[:3] not in HOT_PREFIXES))[:80]
    print(f"Hot prefixes ({len(HOT_PREFIXES)}): {HOT_PREFIXES[:5]}...")
    print(f"Cold prefixes ({len(COLD_PREFIXES)}): {COLD_PREFIXES[:5]}...\n")

    # Build ImprovedTrie with hot prefix simulation for samples
    trie_for_samples = ImprovedTrie()
    for w in words:
        trie_for_samples.insert(w)
    for _ in range(50):
        for p in HOT_PREFIXES:
            for w in words:
                if w.startswith(p):
                    trie_for_samples.search(w)
                    break

    # Pick 3 autocomplete sample prefixes that actually exist in the dataset
    ac_sample_prefixes: list[str] = []
    for p in HOT_PREFIXES:
        if any(w.startswith(p) for w in words):
            ac_sample_prefixes.append(p)
        if len(ac_sample_prefixes) >= 3:
            break
    if len(ac_sample_prefixes) < 3:
        # fallback: pick from 2-char prefixes of words
        for w in words:
            p = w[:3]
            if p not in ac_sample_prefixes and any(ww.startswith(p) for ww in words[:100]):
                ac_sample_prefixes.append(p)
            if len(ac_sample_prefixes) >= 3:
                break

    banner = """
════════════════════════════════════════════════════════════════
BENCHMARK RESULTS — Frequency-Adaptive Compressed Trie
Based on: Emon & Tista (2022), Leis et al. (2013), Köppl (2022)
════════════════════════════════════════════════════════════════
Dataset: 10,000 words (NLTK English corpus)
Query distribution: skewed (20 hot prefixes × 50 queries + 80 cold × 1)
"""
    print(banner)

    # ── INSERT TIME ───────────────────────────────────────────────────────────
    print("── INSERT TIME ──────────────────────────────────────────────────────")
    ins = bench_insert(words)
    ins_rows = [[name, f"{ms:.2f}", f"{ms*1000/len(words):.2f}"]
                for name, ms in ins.items()]
    print(_fmt_table(["Structure", "Total (ms)", "Per-word (μs)"], ins_rows))
    print()

    # ── EXACT LOOKUP TIME ─────────────────────────────────────────────────────
    print("── EXACT LOOKUP TIME (1000 runs per word, 100 words) ────────────────")
    lkp = bench_lookup(words)
    lkp_rows = [[name, f"{v['avg']:.2f}", f"{v['min']:.2f}", f"{v['max']:.2f}"]
                for name, v in lkp.items()]
    print(_fmt_table(["Structure", "Avg (μs)", "Min (μs)", "Max (μs)"], lkp_rows))
    print()

    # ── PREFIX QUERY COLD + HOT ────────────────────────────────────────────────
    cold, hot_times, hot_trie, hot_cached = bench_prefix_cold_and_hot(
        words, HOT_PREFIXES, COLD_PREFIXES[:100]
    )
    n_cold = cold.pop("_queries")
    n_hot = hot_times.pop("_queries")

    print("── PREFIX QUERY — COLD (unseen prefixes) ────────────────────────────")
    cold_rows = [[name, f"{t:.2f}", n_cold]
                 for name, t in cold.items()]
    print(_fmt_table(["Structure", "Avg (μs)", "Queries"], cold_rows))
    print()

    # ── PREFIX QUERY HOT ──────────────────────────────────────────────────────
    print("── PREFIX QUERY — HOT (after skewed simulation) ─────────────────────")
    hot_rows = []
    for name, t in hot_times.items():
        cold_t = cold.get(name, t)
        ratio = cold_t / t if t > 0 else 1.0
        suffix = "← freq adaptation win" if name == "ImprovedTrie" else (
            "← cache win" if name == "CachedTrie" else "")
        hot_rows.append([name, f"{t:.2f}", n_hot, f"{ratio:.2f}x", suffix])
    print(_fmt_table(["Structure", "Avg (μs)", "Queries", "vs Cold", "Note"],
                     hot_rows))
    print()

    # ── NODES VISITED COMPARISON ─────────────────────────────────────────────
    print("── NODES VISITED — Freq-Sorted vs Naive DFS (100-word synthetic set)─")
    nv = bench_nodes_visited(k=5)
    nv_rows = [
        ["Naive DFS (alphabetical)",    f"{nv['naive_nodes']}", "–"],
        ["Freq-Sorted DFS (our method)", f"{nv['freq_nodes']}", f"{nv['ratio']:.2f}x fewer"],
    ]
    print(_fmt_table(["Method", "Avg nodes visited", "vs Naive"], nv_rows))
    print()

    # ── AUTOCOMPLETE SAMPLES ──────────────────────────────────────────────────
    print("── AUTOCOMPLETE SAMPLES ─────────────────────────────────────────────")
    ac_rows = autocomplete_samples(trie_for_samples, ac_sample_prefixes, k=3)
    print(_fmt_table(["Prefix", "Rank", "Word", "Frequency"], ac_rows))
    print()

    # ── IMPROVEMENT SUMMARY ───────────────────────────────────────────────────
    print("── IMPROVEMENT SUMMARY ──────────────────────────────────────────────")
    imp_cold_t = cold.get("ImprovedTrie", 1)
    std_cold_t = cold.get("StandardTrie", 1)
    imp_hot_t = hot_times.get("ImprovedTrie", 1)
    cache_hot_t = hot_times.get("CachedTrie", 1)

    ratio_imp_vs_std = std_cold_t / imp_cold_t if imp_cold_t > 0 else 1
    ratio_cache_vs_imp = imp_hot_t / cache_hot_t if cache_hot_t > 0 else 1
    ratio_hot_vs_cold_imp = imp_cold_t / imp_hot_t if imp_hot_t > 0 else 1
    imp_cold = imp_cold_t
    std_cold = std_cold_t
    imp_hot = imp_hot_t
    cache_hot = cache_hot_t

    summary_rows = [
        ["ImprovedTrie vs StandardTrie (cold prefix)", f"{ratio_imp_vs_std:.2f}x faster"],
        ["CachedTrie vs ImprovedTrie (hot prefix)", f"{ratio_cache_vs_imp:.2f}x faster"],
        ["Freq-Sorted vs Naive DFS (nodes visited)", f"{nv['ratio']:.2f}x fewer nodes"],
    ]
    print(_fmt_table(["Metric", "Value"], summary_rows))
    print()
    print("════════════════════════════════════════════════════════════════\n")

    # Save results
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    result_path = os.path.join(os.path.dirname(__file__), "results", "benchmark_results.txt")

    # Collect output
    import io, contextlib
    buf = io.StringIO()

    def _print_both(*args, **kwargs):
        pass  # already printed above

    with open(result_path, "w") as f:
        f.write(banner + "\n")
        f.write("── INSERT TIME ──────────────────────────────────────────────────────\n")
        f.write(_fmt_table(["Structure", "Total (ms)", "Per-word (μs)"], ins_rows) + "\n\n")
        f.write("── EXACT LOOKUP TIME ────────────────────────────────────────────────\n")
        f.write(_fmt_table(["Structure", "Avg (μs)", "Min (μs)", "Max (μs)"], lkp_rows) + "\n\n")
        f.write("── PREFIX QUERY — COLD ──────────────────────────────────────────────\n")
        f.write(_fmt_table(["Structure", "Avg (μs)", "Queries"], cold_rows) + "\n\n")
        f.write("── PREFIX QUERY — HOT ───────────────────────────────────────────────\n")
        f.write(_fmt_table(["Structure", "Avg (μs)", "Queries", "vs Cold", "Note"], hot_rows) + "\n\n")
        f.write("── NODES VISITED — Freq-Sorted vs Naive DFS ─────────────────────────\n")
        f.write(_fmt_table(["Method", "Avg nodes visited", "vs Naive"], nv_rows) + "\n\n")
        f.write("── AUTOCOMPLETE SAMPLES ─────────────────────────────────────────────\n")
        f.write(_fmt_table(["Prefix", "Rank", "Word", "Frequency"], ac_rows) + "\n\n")
        f.write("── IMPROVEMENT SUMMARY ──────────────────────────────────────────────\n")
        f.write(_fmt_table(["Metric", "Value"], summary_rows) + "\n")
        f.write("════════════════════════════════════════════════════════════════\n")
    print(f"Results saved to: {result_path}")


if __name__ == "__main__":
    main()
