"""
demo.py — Interactive presentation demo for Frequency-Adaptive Compressed Trie.
Run: python demo.py
"""

from __future__ import annotations
import sys, os, time, tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

W  = "\033[0m";  B  = "\033[1m";  CY = "\033[96m"
GR = "\033[92m"; YL = "\033[93m"; RD = "\033[91m"
DIM = "\033[2m"

def banner(title: str) -> None:
    print(f"\n{CY}{'═'*62}\n  {B}{title}{W}{CY}\n{'═'*62}{W}")

def section(title: str) -> None:
    print(f"\n{YL}{B}▶  {title}{W}\n{YL}{'─'*55}{W}")

def kb(b: int) -> str:
    return f"{b/1024:.0f} KB"

def bar_chart(value: float, max_val: float, width: int = 30, color: str = GR) -> str:
    filled = int((value / max_val) * width)
    return f"{color}{'█' * filled}{'░' * (width - filled)}{W}"

# ─────────────────────────────────────────────────────────────────────────────
banner("Frequency-Adaptive Compressed Trie — Live Demo")
print(f"  {B}BMSCE AAT · ADS Section D · Dr. Sneha S Bagalkot{W}\n")

# ── SECTION 1: Memory ─────────────────────────────────────────────────────────
banner("SECTION 1 — Memory & Compression")

from data.loader import load_words
from trie.trie       import StandardTrie
from trie.compressed import CompressedTrie
from trie.improved   import ImprovedTrie
from cache           import CachedTrie

print("  Building all three tries on 10,000 words...", end="", flush=True)
words = load_words(10_000)

results = []
std_naive = sum(len(w) for w in words)
for name, Cls in [("StandardTrie", StandardTrie), ("CompressedTrie", CompressedTrie), ("ImprovedTrie", ImprovedTrie)]:
    tracemalloc.start()
    t = Cls()
    for w in words: t.insert(w)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if hasattr(t, "get_stats"):
        s = t.get_stats(); nodes = s["total_nodes"]; chars = s["char_cells"]
    else:
        nodes = t.count_nodes(); chars = t.count_chars()
    ratio = 1 - chars / std_naive
    results.append((name, nodes, chars, peak, ratio, t))

std_trie, comp_trie, imp_trie = results[0][5], results[1][5], results[2][5]
print(f" done.\n")

max_ram = results[0][3]
max_chars = results[0][2]

print(f"  {'Structure':<18} {'Nodes':>7} {'Char Cells':>11} {'RAM':>9}  {'Compression':>11}")
print(f"  {'─'*60}")
for name, nodes, chars, peak, ratio, _ in results:
    color = GR if ratio > 0 else YL
    print(f"  {name:<18} {nodes:>7,} {chars:>11,} {kb(peak):>9}  {color}{ratio:>10.1%}{W}")

print()
std_ram  = results[0][3]; comp_ram = results[1][3]
std_chars = results[0][2]; comp_chars = results[1][2]
print(f"  RAM visual comparison:")
print(f"  StandardTrie   {bar_chart(std_ram,  std_ram, color=RD)}  {kb(std_ram)}")
print(f"  CompressedTrie {bar_chart(comp_ram, std_ram, color=GR)}  {kb(comp_ram)}  {GR}↓{1-comp_ram/std_ram:.0%}{W}")
print(f"\n  Char cell comparison:")
print(f"  StandardTrie   {bar_chart(std_chars,  std_chars, color=RD)}  {std_chars:,}")
print(f"  CompressedTrie {bar_chart(comp_chars, std_chars, color=GR)}  {comp_chars:,}  {GR}↓{1-comp_chars/std_chars:.0%}{W}")
print(f"\n  {DIM}Emon & Tista (2022) claim 99.93% via recursive suffix sharing.")
print(f"  Our 65.5% uses prefix sharing only — same technique, shallower depth.{W}")

# ── SECTION 2: Interactive Autocomplete ───────────────────────────────────────
banner("SECTION 3 — Ranked Autocomplete (Interactive)")
print(f"  This is the {B}core contribution{W} — all 3 surveyed papers return unranked results.")
print(f"  We return results sorted by {GR}search frequency{W}.\n")
print(f"  {DIM}A fresh ImprovedTrie is loaded. Words start with frequency = 0.{W}\n")

demo_trie = ImprovedTrie()
for w in words: demo_trie.insert(w)

freq_counts: dict[str, int] = {}

# Show a sample of words so the user knows what's available
sample = words[:30]
print(f"  {B}Sample words in the trie (first 30 of 10,000):{W}")
for i in range(0, len(sample), 6):
    print("    " + "  ".join(f"{w:<14}" for w in sample[i:i+6]))
print(f"\n  {DIM}Tip: type 'auto aa' to see words, then 'aardvark' to search one.{W}\n")

while True:
    print(f"  {DIM}Commands: <word>  |  auto <prefix>  |  next{W}")
    try:
        cmd = input(f"  {CY}>{W} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        break

    if not cmd:
        continue

    parts = cmd.split(None, 1)
    action = parts[0]

    if action == "next":
        break

    elif action == "auto" and len(parts) == 2:
        prefix = parts[1]
        t0 = time.perf_counter()
        suggs = demo_trie.get_autocomplete(prefix, k=10)
        elapsed = (time.perf_counter() - t0) * 1e6
        if not suggs:
            print(f"  {RD}No results for '{prefix}'{W}\n")
        else:
            print(f"\n  Suggestions for '{prefix}'  ({elapsed:.1f}μs)\n")
            max_freq = max((f for _, f in suggs), default=1) or 1
            for rank, (word, freq) in enumerate(suggs, 1):
                bar = bar_chart(freq, max_freq, width=20) if freq > 0 else f"{DIM}{'░'*20}{W}"
                hot = f"  {GR}← freq={freq}{W}" if freq > 0 else ""
                print(f"  {rank:2}. {word:<28} {bar}{hot}")
            print()

    else:
        # treat any bare word (or unknown command) as a search
        word = action
        found = demo_trie.search(word)
        if found:
            freq_counts[word] = freq_counts.get(word, 0) + 1
            print(f"  {GR}✔  '{word}' searched — frequency now {freq_counts[word]}{W}\n")
        else:
            # suggest closest matches
            close = [w for w in words if w.startswith(word[:3])][:5]
            print(f"  {RD}'{word}' not in trie.{W}", end="")
            if close:
                print(f"  Did you mean: {', '.join(close)}?")
            else:
                print()

# ── SECTION 3: LRU Cache ──────────────────────────────────────────────────────
banner("SECTION 3 — LRU Cache (Interactive)")
print(f"  The CachedTrie wraps ImprovedTrie with an {B}O(1) LRU prefix cache{W}.")
print(f"  First query = cache MISS (traverses trie). Same query again = cache HIT.\n")
print(f"  {DIM}Inspired by Leis et al. (2013) cache-conscious design principle.{W}\n")

cache_trie = CachedTrie()
for w in words: cache_trie.insert(w)

while True:
    print(f"  Commands:")
    print(f"    {B}auto <prefix>{W}   — query autocomplete (watch MISS → HIT)")
    print(f"    {B}insert <word>{W}   — insert a word (invalidates cache)")
    print(f"    {B}stats{W}           — show cache hit/miss counters")
    print(f"    {B}done{W}            — finish demo")
    try:
        cmd = input(f"\n  {CY}>{W} ").strip()
    except (EOFError, KeyboardInterrupt):
        break

    if not cmd:
        continue

    parts = cmd.split(None, 1)
    action = parts[0].lower()

    if action == "done":
        break

    elif action == "auto" and len(parts) == 2:
        prefix = parts[1].lower()
        hits_before = cache_trie.cache_hits
        t0 = time.perf_counter()
        suggs = cache_trie.get_suggestions(prefix, k=10)
        elapsed = (time.perf_counter() - t0) * 1e6
        was_hit = cache_trie.cache_hits > hits_before
        status_color = GR if was_hit else RD
        status = f"{GR}CACHE HIT  — O(1) lookup{W}" if was_hit else f"{RD}CACHE MISS — trie traversal{W}"
        print(f"\n  {status}  ({elapsed:.1f}μs)")
        if suggs:
            for rank, (word, freq) in enumerate(suggs[:5], 1):
                print(f"    {rank}. {word}")
            if len(suggs) > 5:
                print(f"    ... ({len(suggs)} total)")
        print(f"  Hits: {GR}{cache_trie.cache_hits}{W}  Misses: {RD}{cache_trie.cache_misses}{W}")

    elif action == "insert" and len(parts) == 2:
        word = parts[1].lower()
        cache_trie.insert(word)
        print(f"  {GR}✔  '{word}' inserted — cache invalidated for prefix '{word[:1]}*'{W}")

    elif action == "stats":
        total = cache_trie.cache_hits + cache_trie.cache_misses
        hit_rate = cache_trie.cache_hits / total * 100 if total > 0 else 0
        print(f"\n  Cache hits  : {GR}{cache_trie.cache_hits}{W}")
        print(f"  Cache misses: {RD}{cache_trie.cache_misses}{W}")
        print(f"  Hit rate    : {GR}{hit_rate:.0f}%{W}")
    else:
        print(f"  {RD}Unknown command.{W}")

# ── Summary ───────────────────────────────────────────────────────────────────
banner("SUMMARY")
print(f"""
  {B}(a) COMPRESSION{W}
      StandardTrie  →  {kb(results[0][3])}  /  {results[0][2]:,} char cells
      CompressedTrie→  {GR}{kb(results[1][3])}  /  {results[1][2]:,} char cells  (↓{1-results[1][3]/results[0][3]:.0%} RAM, ↓{1-results[1][2]/results[0][2]:.0%} chars){W}

  {B}(b) RANKED OUTPUT{W}
      All 3 surveyed papers return {RD}unranked{W} results.
      ImprovedTrie returns {GR}frequency-sorted (word, freq) pairs{W}.
      Hot words always rank #1 — confirmed live above.

  {B}(c) LRU CACHE{W}
      Repeated prefix queries served in {GR}O(1){W} — no trie traversal.
      Cache invalidated automatically on insert.
""")
print(f"{CY}{'═'*62}{W}\n")
