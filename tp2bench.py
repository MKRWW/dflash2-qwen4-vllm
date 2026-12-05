#!/usr/bin/env python3
"""Decode and prefill bench against an OpenAI endpoint: tp2bench.py <base_url> <label>
Solo decode (3x), parallel decode at 4/8/16 (2x each), prefill of ~60K and ~150K tokens.
Writes one JSON line per measurement to tp2-<label>.jsonl in the current directory.
Env: MODEL (served model name, default q4). The prefill runs need --max-model-len >= ~180K."""
import json, os, sys, time, random, urllib.request, concurrent.futures as cf

BASE, LABEL = sys.argv[1], sys.argv[2]
MODEL = os.environ.get("MODEL", "q4")  # served model name
OUT = f"tp2-{LABEL}.jsonl"
CODE = "Schreibe in Python eine vollstaendige Klasse LRUCache mit get/put, Typannotationen, Docstrings und 8 pytest-Tests. Nur Code."
TEXT = "Schreibe einen ausfuehrlichen deutschen Aufsatz (ca. 600 Woerter) ueber die Geschichte des analogen Synthesizers."


def chat(prompt, max_tokens, timeout=1800):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "top_p": 0.95, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    return r["usage"], time.time() - t0


def log(rec):
    rec["label"] = LABEL
    print(json.dumps(rec), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


chat("Hallo", 50)  # warmup
chat(CODE, 300)
for task, p in (("code", CODE), ("text", TEXT)):
    for rep in range(3):
        u, dt = chat(p, 700)
        log({"kind": "solo", "task": task, "rep": rep, "tokens": u["completion_tokens"], "secs": round(dt, 2),
             "tps": round(u["completion_tokens"] / dt, 1)})

for n in (4, 8, 16):
    for rep in range(2):
        prompts = [CODE if i % 2 == 0 else TEXT for i in range(n)]
        t0 = time.time()
        with cf.ThreadPoolExecutor(n) as ex:
            res = list(ex.map(lambda p: chat(p, 500), prompts))
        dt = time.time() - t0
        toks = sum(u["completion_tokens"] for u, _ in res)
        log({"kind": "parallel", "n": n, "rep": rep, "tokens": toks, "secs": round(dt, 2), "agg_tps": round(toks / dt, 1),
             "per_req_tps": round(sum(u["completion_tokens"] / d for u, d in res) / n, 1)})

random.seed(7)
words = "Synthesizer Oszillator Filter Huellkurve Modulation Sequenzer Patch Kabel Spannung Frequenz".split()
for target in (60000, 150000):
    filler = [" ".join(random.choice(words) for _ in range(12)) + "." for _ in range(int(target / 22))]
    filler.insert(len(filler) * 2 // 3, "Wichtig: Der geheime Code fuer den Tresor lautet 4711-KASTANIE.")
    doc = " ".join(filler) + f" (Lauf {target})"
    try:
        u, dt = chat(doc + "\n\nFrage: Wie lautet der geheime Code fuer den Tresor? Nur den Code.", 30)
        log({"kind": "prefill", "target": target, "prompt_tokens": u["prompt_tokens"], "secs": round(dt, 1),
             "prefill_tps": round(u["prompt_tokens"] / dt, 0)})
        u, dt = chat(doc + "\n\nFrage: Schreibe danach einen Absatz ueber Filter.", 400)
        log({"kind": "decode_after_prefill", "target": target, "prompt_tokens": u["prompt_tokens"],
             "tokens": u["completion_tokens"], "secs": round(dt, 1)})
    except Exception as e:
        log({"kind": "prefill", "target": target, "error": str(e)[:200]})
print("TP2BENCH_DONE")
