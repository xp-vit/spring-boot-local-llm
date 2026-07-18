#!/usr/bin/env python3
"""Benchmark quantized 7-9B models on the transaction-categorization task via the
local Ollama API. Uses JSON-schema constrained output (same as Spring AI's
BeanOutputConverter path). Emits per-model tokens/sec, cold start, VRAM, accuracy.

All measurement is on the local box. No data leaves the machine.
"""
import json, subprocess, sys, time, urllib.request, os

OLLAMA = "http://localhost:11434"
OLLAMA_BIN = os.path.expanduser("~/.local/opt/ollama/bin/ollama")
DATASET = json.load(open(os.path.join(os.path.dirname(__file__), "dataset.json")))
WARM_RUNS = 3  # repeat the full dataset this many times for warm tok/s

CATEGORIES = ["GROCERIES","DINING","TRANSPORT","UTILITIES","RENT","HEALTHCARE",
              "ENTERTAINMENT","SHOPPING","INCOME","OTHER"]

# JSON schema Ollama enforces during decoding — mirrors the Spring AI record.
SCHEMA = {
    "type": "object",
    "properties": {
        "merchant": {"type": "string"},
        "amount": {"type": "number"},
        "date": {"type": "string"},
        "category": {"type": "string", "enum": CATEGORIES},
        "reasoning": {"type": "string"},
    },
    "required": ["merchant","amount","date","category","reasoning"],
}

# Zero-shot: no category guidance. Tests the model's raw world knowledge.
SYSTEM_NAIVE = ("You categorize bank transactions for a personal budgeting app. "
          "Extract the merchant, the amount as a positive number, and the date "
          "as yyyy-MM-dd. Pick exactly one category from the allowed enum. "
          "Keep reasoning to one short sentence.")

# Guided: category definitions + a few examples. Light prompt engineering any
# real integration would ship. Tests the practical ceiling on this box.
SYSTEM_GUIDED = ("You categorize bank transactions for a personal budgeting app. "
    "Extract the merchant, the amount as a positive number, and the date as "
    "yyyy-MM-dd. Pick exactly one category using these rules:\n"
    "- GROCERIES: supermarkets (Whole Foods, Trader Joe's, Safeway, Kroger)\n"
    "- DINING: restaurants, cafes, coffee shops, fast food (Chipotle, Blue Bottle)\n"
    "- TRANSPORT: rideshare (Uber, Lyft), gas stations (Shell), airlines, transit\n"
    "- UTILITIES: electric, gas, water, internet, phone (PG&E, Comcast)\n"
    "- RENT: rent or mortgage payments\n"
    "- HEALTHCARE: pharmacies (CVS), clinics, labs (Quest), doctors, insurance\n"
    "- ENTERTAINMENT: streaming, games, events (Netflix, Spotify)\n"
    "- SHOPPING: retail and online goods (Amazon, Best Buy, Target)\n"
    "- INCOME: payroll, deposits, refunds\n"
    "- OTHER: peer-to-peer transfers (Venmo, Zelle), anything unclear\n"
    "Examples: 'SAFEWAY #12' -> GROCERIES. 'SHELL OIL' -> TRANSPORT. "
    "'CVS/PHARMACY' -> HEALTHCARE. 'VENMO PAYMENT TO ALICE' -> OTHER. "
    "Keep reasoning to one short sentence.")

SYSTEM = SYSTEM_NAIVE  # overridden per-mode in run_model

def api(path, payload, stream=False):
    req = urllib.request.Request(OLLAMA + path,
        data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    return urllib.request.urlopen(req, timeout=600)

def unload(model):
    # keep_alive 0 evicts the model from VRAM
    try:
        api("/api/generate", {"model": model, "keep_alive": 0,
                              "prompt": "", "stream": False}).read()
    except Exception:
        pass
    time.sleep(2)

def gpu_used_mib():
    out = subprocess.run(["nvidia-smi","--query-gpu=memory.used",
        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.strip().split("\n")[0])

def ps_size(model):
    out = subprocess.run([OLLAMA_BIN,"ps"], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        if ln.startswith(model.split(":")[0]):
            return ln  # full row: SIZE + PROCESSOR (GPU/CPU split)
    return "not-loaded"

def chat(model, line, system=SYSTEM_NAIVE):
    payload = {
        "model": model,
        "messages": [{"role":"system","content":system},
                     {"role":"user","content":f"Bank statement line: {line}"}],
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 4096},
    }
    r = json.loads(api("/api/chat", payload).read())
    return r

def cold_start(model):
    """Load from disk cache + first inference. Returns load_ms and total wall ms."""
    unload(model)
    t0 = time.time()
    r = chat(model, DATASET[0]["line"])
    wall = (time.time() - t0) * 1000
    return {
        "load_ms": r.get("load_duration",0)/1e6,
        "cold_wall_ms": wall,
        "cold_prompt_eval_ms": r.get("prompt_eval_duration",0)/1e6,
        "cold_first_resp_tokens": r.get("eval_count",0),
    }

def run_model(model):
    print(f"\n=== {model} ===", flush=True)
    result = {"model": model}
    base_vram = gpu_used_mib()
    try:
        cs = cold_start(model)
    except Exception as e:
        result["status"] = "FAIL_LOAD"; result["error"] = str(e)[:200]
        print("  LOAD FAILED:", e); return result
    result.update(cs)
    loaded_vram = gpu_used_mib()
    result["vram_delta_mib"] = loaded_vram - base_vram
    result["ollama_ps"] = ps_size(model)

    # Warm passes: aggregate token counts & durations, score accuracy on pass 1
    gen_tok = gen_ns = pr_tok = pr_ns = 0
    correct = parse_ok = total = 0
    preds = []
    for r_i in range(WARM_RUNS):
        for d in DATASET:
            try:
                r = chat(model, d["line"])
            except Exception as e:
                result["status"] = "FAIL_RUN"; result["error"] = str(e)[:200]
                return result
            gen_tok += r.get("eval_count",0); gen_ns += r.get("eval_duration",0)
            pr_tok  += r.get("prompt_eval_count",0); pr_ns += r.get("prompt_eval_duration",0)
            if r_i == 0:
                total += 1
                try:
                    obj = json.loads(r["message"]["content"])
                    parse_ok += 1
                    pred = obj.get("category","")
                    ok = (pred == d["gold"])
                    correct += ok
                    preds.append({"line":d["line"][:40],"gold":d["gold"],
                                  "pred":pred,"ok":ok})
                except Exception:
                    preds.append({"line":d["line"][:40],"gold":d["gold"],
                                  "pred":"PARSE_FAIL","ok":False})
    result["status"] = "OK"
    result["gen_tok_per_s"] = round(gen_tok/(gen_ns/1e9),1) if gen_ns else 0
    result["prompt_tok_per_s"] = round(pr_tok/(pr_ns/1e9),1) if pr_ns else 0
    result["parse_rate"] = f"{parse_ok}/{total}"
    result["accuracy_naive"] = f"{correct}/{total}"
    result["accuracy_naive_pct"] = round(100*correct/total,1) if total else 0
    result["preds_naive"] = preds

    # Guided-prompt accuracy pass (model still warm, single pass)
    g_correct = g_total = 0
    g_preds = []
    for d in DATASET:
        r = chat(model, d["line"], system=SYSTEM_GUIDED)
        g_total += 1
        try:
            pred = json.loads(r["message"]["content"]).get("category","")
        except Exception:
            pred = "PARSE_FAIL"
        ok = (pred == d["gold"]); g_correct += ok
        g_preds.append({"line":d["line"][:40],"gold":d["gold"],"pred":pred,"ok":ok})
    result["accuracy_guided"] = f"{g_correct}/{g_total}"
    result["accuracy_guided_pct"] = round(100*g_correct/g_total,1) if g_total else 0
    result["preds_guided"] = g_preds

    print(f"  VRAM {result['ollama_ps'].split()[2]}{result['ollama_ps'].split()[3]} | "
          f"gen {result['gen_tok_per_s']} tok/s | prompt {result['prompt_tok_per_s']} tok/s | "
          f"acc naive {result['accuracy_naive']} guided {result['accuracy_guided']} | "
          f"cold {result['load_ms']:.0f}ms", flush=True)
    unload(model)
    return result

def main():
    models = sys.argv[1:] if len(sys.argv) > 1 else [
        "llama3.1:8b-instruct-q4_K_M",
        "mistral:7b-instruct-v0.3-q4_K_M",
        "qwen2.5:7b-instruct-q4_K_M",
        "gemma2:9b-instruct-q4_K_M",
        "phi3.5:3.8b-mini-instruct-q4_K_M",
    ]
    results = [run_model(m) for m in models]
    out = os.path.join(os.path.dirname(__file__), "results.json")
    json.dump(results, open(out,"w"), indent=2)
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
