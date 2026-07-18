# Private LLM in Java: Ollama + Spring AI

Minimal, reproducible companion repo for the blog post *"Run a Private LLM in Your
Java App: Ollama + Spring AI for Regulated SaaS."*

A Spring Boot 4 service that categorizes bank-statement lines into budget
categories using a **local** quantized 7-9B model via Ollama. The transaction
text never leaves the machine — no cloud LLM, no third-party processor.

## The task (private-data-shaped)

Personal-finance / budgeting SaaS: turn a raw bank-statement line into a typed
record `{merchant, amount, date, category, reasoning}`. This is the shape of the
work small local models are *good enough* for — extraction + classification over
short, structured text — and exactly the data you cannot ship to a cloud API.

## Endpoints

| Method | Path | Body | Returns |
|--------|------|------|---------|
| POST | `/categorize` | statement line (text/plain) | JSON `CategorizedTransaction` (structured output) |
| POST | `/explain` | statement line (text/plain) | SSE token stream |

## Run

```bash
# 1. Ollama up + model pulled
ollama serve &
ollama pull qwen2.5:7b-instruct-q4_K_M

# 2. Spring Boot app
./gradlew bootRun
```

```bash
curl -s -X POST localhost:8080/categorize -H 'Content-Type: text/plain' \
  -d 'POS PURCHASE WHOLE FOODS MKT #123 AUSTIN TX 2026-07-14 $84.32'
# {"merchant":"WHOLE FOODS MKT #123 AUSTIN TX","amount":84.32,
#  "date":"2026-07-14","category":"GROCERIES","reasoning":"Whole Foods is a grocery store."}
```

## Gotcha we hit (Spring Boot 4 + Spring AI 2.0)

The Ollama starter pulls `reactor-netty` transitively. Spring Boot 4's `RestClient`
then auto-selects the reactor-netty request factory, whose `block()` is illegal on
its own event loop — every `ChatClient.call()` throws
`block()/blockFirst()/blockLast() are blocking`. Fix in `application.properties`:

```properties
spring.http.client.factory=jdk
spring.http.client.read-timeout=120s
```

## Benchmark

`bench/bench.py` drives the Ollama API directly (JSON-schema constrained output,
same path Spring AI's `BeanOutputConverter` uses) across the model shortlist and
records tokens/sec, cold start, VRAM, and task accuracy against
`bench/dataset.json` (20 synthetic labeled lines). See `bench/results.json` and
the numbers table in the blog post. All measurement is on the disclosed rig below.

## Rig (disclosure)

- GPU: NVIDIA GeForce RTX 2060 SUPER, 8 GB VRAM (~6.4 GB free with desktop running)
- Driver 610.43.02, CUDA UMD 13.3
- CPU: AMD Ryzen 9 7950X3D, 93 GB RAM
- OS: Manjaro Linux, kernel 6.12.94
- Ollama 0.32.1 (`OLLAMA_NUM_PARALLEL=1`, model dir on tmpfs)
- Spring Boot 4.1.0, Spring AI 2.0.0, JDK 25 (Corretto)
- All model tags pinned to `q4_K_M` quant (never `:latest`)
