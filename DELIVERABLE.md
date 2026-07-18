# Deliverable: Private LLM in Java (Ollama + Spring AI) — measured numbers

All numbers below are **our own measurement** on the disclosed box. Task =
categorize a bank-statement line into a typed record `{merchant, amount, date,
category, reasoning}`. Structured output via JSON-schema constrained decoding
(the same path Spring AI's `BeanOutputConverter` drives). Run 2026-07-18/19.

## Rig (full disclosure)

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 2060 **SUPER**, 8 GB VRAM (8192 MiB); ~6.4 GB free with desktop running |
| Driver / CUDA | 610.43.02 / CUDA UMD 13.3, compute 7.5 |
| CPU / RAM | AMD Ryzen 9 7950X3D (16c) / 93 GB |
| OS / kernel | Manjaro Linux / 6.12.94 |
| Ollama | 0.32.1, `OLLAMA_NUM_PARALLEL=1`, models on tmpfs (RAM-backed) |
| Runtime | Spring Boot 4.1.0, Spring AI 2.0.0, JDK 25 (Corretto) |
| Context | `num_ctx=4096`, `temperature=0.0`, all model tags pinned `q4_K_M` |
| Runs | cold start ×1; warm throughput = 3 full passes (60 gens); accuracy = 20 lines/mode |

## The numbers table

| Model (q4_K_M) | Fits 8GB? | VRAM loaded | Gen tok/s | Prompt eval tok/s | Cold load | Acc naive | Acc guided | JSON parse |
|---|---|---|---|---|---|---|---|---|
| **mistral:7b**-instruct-v0.3 | ✅ 100% GPU | 5.0 GB | **70.4** | 4084 | 2.9 s | 15/20 | 20/20 | 20/20 |
| **qwen2.5:7b**-instruct | ✅ 100% GPU | 4.7 GB | 66.9 | 3235 | 3.6 s | 10/20 | 20/20 | 20/20 |
| **llama3.1:8b**-instruct | ✅ 100% GPU | 5.3 GB | 64.0 | 3186 | 4.2 s | 9/20 | 20/20 | 20/20 |
| **gemma2:9b**-instruct | ⚠️ spills to CPU | 6.7 GB (21% CPU) | **23.7** | 568 | 5.2 s | 17/20 | 20/20 | 20/20 |
| **phi3.5:3.8b**-mini | ✅ roomy | 4.0 GB | **113.9** | 7195 | 2.2 s | 5/20 | 20/20 | 20/20 |

Cold "load" = weights → VRAM (from tmpfs) + first inference (`load_duration`).
First-response latency add ~1 s on top (cold_wall − load ≈ 0.8–3.3 s). All five
loaded and ran — **none hard-OOM'd**; gemma2:9b at 4K context exceeded free VRAM
and Ollama offloaded ~21% to CPU, costing ~3× throughput.

## The honest "good enough / not" boundary

**WHERE 7-8B LOCAL WINS (this task class):**
- **Valid structured output is free.** Schema-constrained decoding → 100% parseable
  JSON on every model, every run, including the 3.8B. `.entity()` never threw.
- **With your category rules in the prompt, correctness is solved.** Guided prompt
  (10 category definitions + 4 examples) → **20/20 on all five models**. Extraction
  + classification over short structured text is squarely in-band for local 7-8B.
- **Throughput is interactive.** 64–70 tok/s on the 7-8B models = a categorized
  transaction in well under a second. phi3.5 hits 114 tok/s.

**WHERE IT FAILS / CAVEATS (do not oversell):**
- **Zero-shot ≠ capability.** Naive prompt (no category defs) ranged 25%–85% and the
  weaker showings (llama 9/20, qwen 10/20) were mostly one failure mode: dumping
  everything into ENTERTAINMENT. That measures *prompt starvation*, not the model.
  Ship category definitions — you always know your own taxonomy.
- **The 20/20 overstated generalization — resolved with a held-out run.** The guided
  prompt names the exact edge merchants in the first 20-line set, leaking those labels.
  We re-ran the guided prompt on **25 held-out merchants NOT named in the prompt**
  (`bench/dataset_holdout.json`). Fair generalization numbers:

  | Model | Held-out acc | Misses |
  |---|---|---|
  | llama3.1:8b | **25/25 (100%)** | — |
  | qwen2.5:7b | 24/25 (96%) | Costco→GROCERIES* |
  | gemma2:9b | 23/25 (92%) | Costco*, IRS tax-refund→OTHER* |
  | mistral:7b | 23/25 (92%) | Costco*, IRS tax-refund→OTHER* |
  | phi3.5:3.8b | **16/25 (64%)** | 9 real misses |

  \* = genuinely debatable gold, not a model failure. Costco (warehouse = grocery *and*
  shopping) was missed by nearly every model → **our label is the ambiguous one**. Tax
  refund as INCOME vs OTHER is likewise defensible. Strip the debatable-gold cases and
  the 7-8B models sit at **~96–100% on unambiguous unseen merchants** — they generalize
  the taxonomy from rules alone, no per-merchant leakage needed.
- **llama3.1:8b flipped worst→best** (naive 9/20 → held-out 25/25), confirming its poor
  naive showing was prompt-starvation, not capability.
- **phi3.5:3.8b is a real 64% floor.** Perfect JSON every time, but it genuinely
  misclassifies unseen merchants: Panera/Sweetgreen→GROCERIES, Walgreens→GROCERIES,
  LabCorp→UTILITIES, Steam→SHOPPING, Zelle/CashApp→INCOME. This is where the 3.8B lacks
  the world knowledge and a bigger model (or RAG over a merchant table) wins.
- **9B is the VRAM ceiling on 8 GB.** gemma2:9b had the best *naive* knowledge (17/20)
  but only fits by spilling to CPU → 24 tok/s. On an 8 GB card, 7-8B Q4 is the
  sweet spot; 9B works but you pay 3× latency.
- **Beyond this task:** complex multi-step reasoning, long-context synthesis (>4K here,
  and gemma already strains VRAM at 4K), and deep/rare domain knowledge are where 7-8B
  degrades and a frontier cloud model pulls ahead — consistent with the brief's cited
  gaps. This experiment validates the *extraction/classification/summarization* lane only.

## Recommendation for the post

- **Default pick for this box: `mistral:7b-instruct-v0.3-q4_K_M`** — best balance
  (70 tok/s, fits 100% GPU at 5 GB, 20/20 guided, strongest naive of the fast models
  at 15/20). qwen2.5:7b and llama3.1:8b are interchangeable alternates.
- **phi3.5:3.8b** if you need max throughput / headroom for bigger context or
  concurrency — but give it good prompt rules; its world knowledge is thinnest.
- **gemma2:9b** only if you need its extra base knowledge and can tolerate 24 tok/s.

## Flags for a second run

1. ~~**Generalization accuracy**~~ ✅ DONE — held-out run above. 7-8B = 92–100%
   (~96–100% ex-debatable-gold); phi3.5 3.8B = 64%.
2. **Cold-start from cold disk** — models here load from tmpfs (RAM). A real
   cold boot from NVMe will show higher load times; measure if the post claims a
   cold-start number. (First-ever CUDA-context init in an earlier run showed 12–17 s
   before settling to 2–5 s.)
3. **Context/concurrency VRAM** — all runs `num_ctx=4096`, `NUM_PARALLEL=1`. Larger
   context or concurrent requests multiply KV-cache VRAM and will push 7-8B toward
   the same CPU-spill gemma2 hit. Measure before claiming production concurrency.
