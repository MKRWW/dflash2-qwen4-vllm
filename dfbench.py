#!/usr/bin/env python3
"""Decode bench on one card: dfbench.py <base_url> <label> [metrics_url]
Same prompts and settings as tp2bench.py (ignore_eos, thinking off, 700 tokens solo,
500 per request in parallel). Solo code/text 3x each, parallel 2/4/8 2x each, plus
one realistic run without ignore_eos (thinking on, a mixed German/code request).
Reads the spec-decode counters from /metrics before and after each block, so every
line carries the mean acceptance length of that block. Writes df-<label>.jsonl.
Env: MODEL (served model name, default q4), QUICK=1 (solo and one realistic run only).
The prompts are German on purpose: they are the ones the published numbers come from."""
import json, os, re, sys, time, urllib.request, concurrent.futures as cf

BASE, LABEL = sys.argv[1], sys.argv[2]
METRICS = sys.argv[3] if len(sys.argv) > 3 else BASE.rsplit("/v1", 1)[0] + "/metrics"
MODEL = os.environ.get("MODEL", "q4")  # served model name
OUT = f"df-{LABEL}.jsonl"
CODE = "Schreibe in Python eine vollstaendige Klasse LRUCache mit get/put, Typannotationen, Docstrings und 8 pytest-Tests. Nur Code."
TEXT = "Schreibe einen ausfuehrlichen deutschen Aufsatz (ca. 600 Woerter) ueber die Geschichte des analogen Synthesizers."
REAL = ("Ich habe ein JUCE-Plugin, dessen Parameter-Baum beim Laden eines alten Presets abstuerzt, "
        "wenn ein Parameter fehlt. Erklaere kurz die Ursache und schreibe eine robuste C++-Funktion "
        "loadState(const juce::ValueTree&), die fehlende Felder mit Defaults auffuellt, plus zwei Catch2-Tests.")


def chat(prompt, max_tokens, ignore_eos=True, thinking=False, timeout=1800):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "top_p": 0.95, "ignore_eos": ignore_eos,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    return r["usage"], time.time() - t0


def spec_counters():
    """Sum of accepted draft tokens and of drafts (verification steps) from Prometheus."""
    try:
        txt = urllib.request.urlopen(METRICS, timeout=10).read().decode()
    except Exception:
        return None
    acc = drafts = 0.0
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"(vllm:spec_decode_num_accepted_tokens|vllm:spec_decode_num_drafts)(_total)?(\{[^}]*\})? ([0-9.eE+-]+)", line)
        if m:
            if "accepted" in m.group(1):
                acc += float(m.group(4))
            else:
                drafts += float(m.group(4))
    return acc, drafts


def al(before, after):
    if not before or not after or after[1] - before[1] <= 0:
        return None
    return round(1 + (after[0] - before[0]) / (after[1] - before[1]), 2)


def log(rec):
    rec["label"] = LABEL
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


chat("Hallo", 50)  # warmup
chat(CODE, 300)
for task, p in (("code", CODE), ("text", TEXT)):
    for rep in range(3):
        b = spec_counters()
        u, dt = chat(p, 700)
        log({"kind": "solo", "task": task, "rep": rep, "tokens": u["completion_tokens"], "secs": round(dt, 2),
             "tps": round(u["completion_tokens"] / dt, 1), "al": al(b, spec_counters())})

QUICK = os.environ.get("QUICK") == "1"
for n in (() if QUICK else (2, 4, 8)):
    for rep in range(2):
        prompts = [CODE if i % 2 == 0 else TEXT for i in range(n)]
        b = spec_counters()
        t0 = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            res = list(ex.map(lambda p: chat(p, 500), prompts))
        dt = time.time() - t0
        toks = sum(u["completion_tokens"] for u, _ in res)
        log({"kind": "parallel", "n": n, "rep": rep, "tokens": toks, "secs": round(dt, 2), "agg_tps": round(toks / dt, 1),
             "per_req_tps": round(sum(u["completion_tokens"] / d for u, d in res) / n, 1), "al": al(b, spec_counters())})

for rep in range(1 if QUICK else 2):
    b = spec_counters()
    u, dt = chat(REAL, 6000, ignore_eos=False, thinking=True)
    log({"kind": "real", "rep": rep, "tokens": u["completion_tokens"], "secs": round(dt, 2),
         "tps": round(u["completion_tokens"] / dt, 1), "al": al(b, spec_counters())})
print("DFBENCH_DONE")
