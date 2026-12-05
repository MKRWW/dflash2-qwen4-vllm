#!/usr/bin/env python3
"""Summarize decode speed and draft acceptance from a vLLM server log.

Usage: docker logs <container> 2>&1 | python3 night.py [--since MM-DD HH:MM:SS] [--k 7] [--kv-tokens 658000]

Reads the periodic "Avg prompt throughput ... generation throughput" lines (one per
10-s window) and the "SpecDecoding metrics" lines. Reports how many windows were
busy, the concurrency, decode t/s per window (all, and solo by KV-cache fill), the
overall acceptance length and a per-hour mean.

--since     ignore lines before this log time (format of the vLLM log, e.g. "12-04 21:03:00")
--k         num_speculative_tokens, to turn drafted tokens into drafts (default 7)
--kv-tokens KV-cache capacity in tokens, only used to label the KV-fill buckets
"""
import argparse
import collections
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--since", default="")
ap.add_argument("--k", type=int, default=7)
ap.add_argument("--kv-tokens", type=int, default=0)
args = ap.parse_args()

RUN = re.compile(r"INFO (\d\d-\d\d) (\d\d:\d\d:\d\d).*Avg prompt throughput: ([\d.]+).*generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+).*KV cache usage: ([\d.]+)%")
SPEC = re.compile(r"INFO (\d\d-\d\d) (\d\d:\d\d:\d\d).*Mean acceptance length: ([\d.]+).*Accepted: (\d+) tokens, Drafted: (\d+)")

rows, spec = [], {}
for line in sys.stdin:
    m = RUN.search(line)
    if m:
        d, t, pt, gt, r, w, kv = m.groups()
        if d + " " + t < args.since:
            continue
        rows.append((d + " " + t, float(pt), float(gt), int(r), int(w), float(kv)))
        continue
    m = SPEC.search(line)
    if m:
        d, t, al, acc, dr = m.groups()
        if d + " " + t >= args.since:
            spec[d + " " + t] = (float(al), int(acc), int(dr))

act = [x for x in rows if x[3] > 0]
print("windows active", len(act), "first", act[0][0] if act else "-", "last", act[-1][0] if act else "-")
c = collections.Counter(min(x[3] + x[4], 4) for x in act)
print("concurrency (running+waiting, 4 = 4+):", dict(sorted(c.items())))

dec = [x for x in act if x[2] > 5 and x[1] < 50]  # windows that are mostly decode
toks = sum(x[2] * 10 for x in dec)
print(f"decode windows {len(dec)}, tokens ~{toks:.0f}, mean t/s per window {sum(x[2] for x in dec) / max(len(dec), 1):.0f}")
if dec:
    s = sorted(x[2] for x in dec)
    print(f"decode t/s per window: median {s[len(s) // 2]:.0f}, max {s[-1]:.0f}")

solo = [x for x in dec if x[3] == 1 and x[4] == 0]
if solo:
    s = sorted(x[2] for x in solo)
    q = lambda p: s[min(int(p * len(s)), len(s) - 1)]
    print(f"solo decode windows {len(solo)}: p10 {q(.1):.0f} p25 {q(.25):.0f} median {q(.5):.0f} "
          f"p75 {q(.75):.0f} p90 {q(.9):.0f} max {s[-1]:.0f}")
    print("hist t/s (solo):", dict(sorted(collections.Counter(min(int(v // 50) * 50, 500) for v in s).items())))
    for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 101)):
        g = sorted(x[2] for x in solo if lo <= x[5] < hi)
        if g:
            size = f" (~{lo * args.kv_tokens / 100000:.0f}-{hi * args.kv_tokens / 100000:.0f}K tok)" if args.kv_tokens else ""
            print(f"  kv {lo}-{hi}%{size}: n={len(g)} median {g[len(g) // 2]:.0f} mean {sum(g) / len(g):.0f}")

acc = sum(v[1] for v in spec.values())
dr = sum(v[2] for v in spec.values())
print(f"overall draft acceptance: accepted {acc} of drafted {dr}; AL = {1 + args.k * acc / dr:.2f}" if dr else "no spec metrics")
als = sorted(v[0] for v in spec.values())
if als:
    print("AL hist:", dict(sorted(collections.Counter(min(int(a), args.k) for a in als).items())))

hours = collections.defaultdict(list)
for x in dec:
    hours[x[0][:8]].append(x[2])
print("per hour (decode windows, mean t/s):")
for h in sorted(hours):
    v = hours[h]
    print(f"  {h}h n={len(v)} mean {sum(v) / len(v):.0f}")
