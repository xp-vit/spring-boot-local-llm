#!/usr/bin/env python3
"""Flag #1: fair generalization test. Same GUIDED prompt (category rules + 4
examples), but on held-out merchants NOT named in the prompt. One guided pass per
model. Measures whether small local models generalize the taxonomy to unseen
merchants, vs the 20/20 best-case where the prompt leaked the exact edge cases.
"""
import json, os, sys, importlib.util

HERE = os.path.dirname(__file__)
# reuse chat(), SYSTEM_GUIDED, unload() from bench.py without running its main()
spec = importlib.util.spec_from_file_location("bench", os.path.join(HERE, "bench.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

DATA = json.load(open(os.path.join(HERE, "dataset_holdout.json")))

MODELS = sys.argv[1:] or [
    "llama3.1:8b-instruct-q4_K_M",
    "mistral:7b-instruct-v0.3-q4_K_M",
    "qwen2.5:7b-instruct-q4_K_M",
    "gemma2:9b-instruct-q4_K_M",
    "phi3.5:3.8b-mini-instruct-q4_K_M",
]

out = []
for m in MODELS:
    bench.unload(m)
    correct = 0; preds = []
    for d in DATA:
        try:
            r = bench.chat(m, d["line"], system=bench.SYSTEM_GUIDED)
            pred = json.loads(r["message"]["content"]).get("category", "")
        except Exception as e:
            pred = "PARSE_FAIL"
        ok = (pred == d["gold"]); correct += ok
        preds.append({"line": d["line"][:42], "gold": d["gold"], "pred": pred, "ok": ok})
    total = len(DATA)
    print(f"{m:34} guided held-out: {correct}/{total} ({round(100*correct/total)}%)", flush=True)
    for p in preds:
        if not p["ok"]:
            print(f"   MISS pred={p['pred']:13} gold={p['gold']:12} {p['line']}")
    out.append({"model": m, "accuracy": f"{correct}/{total}",
                "accuracy_pct": round(100*correct/total, 1), "preds": preds})
    bench.unload(m)

json.dump(out, open(os.path.join(HERE, "results_holdout.json"), "w"), indent=2)
print("\nWrote results_holdout.json")
