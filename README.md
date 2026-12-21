# gatewaykit

One OpenAI-compatible endpoint in front of many LLMs: routing, fallback, caching, per-key limits and cost logs.

[![ci](https://github.com/MAJIIDMN/gatewaykit/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/gatewaykit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Results](#results-on-the-toy-traffic) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Serve it](#serve-it) · [Use it in a project](#use-it-in-a-project) · [Roadmap](#roadmap)

This is `make eval` replaying 400 labelled requests through three offline fake providers (no API key, no network):

```text
| config         | answered | limited (402/429) | cost      | cost vs first | quality proxy | cache hits   | sent to strong | overhead p95 ms |
|----------------|----------|-------------------|-----------|---------------|---------------|--------------|----------------|-----------------|
| strong_only    | 380/400  | 20                | $0.049290 | +0.0%         | 95.0%         | 0 (0 false)  | 100.0%         | 0.05            |
| router_nocache | 388/400  | 12                | $0.035457 | -28.1%        | 93.3%         | 0 (0 false)  | 32.5%          | 0.05            |
| toy            | 394/400  | 6                 | $0.016807 | -65.9%        | 93.9%         | 234 (0 false)| 36.9%          | 0.89            |
```

## Why

Teams that call LLMs from several providers keep rewriting the same layer: an OpenAI-style
endpoint, retries and fallback when a provider fails, a cache, rate limits and budgets per team,
and a log of what each request cost. gatewaykit is that layer as a small kit. Each part is a stage
you pick by name in YAML, so a project adds its own providers, router or cache store without
touching the pipeline.

Use it when you want to see and change how the gateway decides things (a routing experiment, a
cache study, a portfolio project). If you need 100+ providers and an admin UI today, run the
LiteLLM proxy instead; gatewaykit's `openai_compat` provider can sit in front of it.

## Results on the toy traffic

All numbers below come from `make eval` and `make chaos` on the committed traffic file
(`evals/traffic/toy.jsonl`, 400 requests, 129 hard). The providers are fakes with known solve
rates, so **quality is a proxy**: the share of answers equal to the labelled answer. It shows the
mechanics (hard prompts reach the strong model, repeats are served from cache), not the quality
of any real model. The rules router is near-perfect here because the toy hard prompts are long;
real traffic is harder to separate.

| Metric (PRD) | Result | How |
|---|---|---|
| Cost vs always-strong | -65.9% with router + cache, -28.1% router only | `make eval` |
| Quality proxy vs always-strong | 93.9% vs 95.0% | `make eval` |
| Availability with the cheap provider down | 100.0% (95 fallbacks, 13 breaker transitions) | `make chaos` |
| Cache false-hit rate | 47.4% at 0.75, 0.0% at 0.85, 0.0% at 0.95 | `make eval` sweep |
| Gateway overhead p95 | 0.89 ms in-process with fake zero-latency providers; over HTTP not measured yet (roadmap) | `make eval` |

The threshold sweep (`make eval`, second table) is the reason the default threshold is 0.9:

```text
| threshold | hit rate | exact | semantic | false hits | false-hit rate | quality proxy |
|-----------|----------|-------|----------|------------|----------------|---------------|
| 0.75      | 82.8%    | 133   | 198      | 157        | 47.4%          | 58.2%         |
| 0.85      | 61.4%    | 219   | 23       | 0          | 0.0%           | 94.4%         |
| 0.95      | 59.1%    | 233   | 0        | 0          | 0.0%           | 93.4%         |
```

At 0.75 the hashing embedder treats "What is the capital of France?" and "What is the capital of
Spain?" as the same question. That is the failure the false-hit column exists to catch.

`make chaos` replays the same traffic with the `cheap` provider failing every call:

```text
| scenario    | availability | answered | failed | fallbacks | attempts per call | breaker transitions | quality proxy | cost      |
|-------------|--------------|----------|--------|-----------|-------------------|---------------------|---------------|-----------|
| normal      | 100.0%       | 394/400  | 0      | 0         | 1.00              | 0                   | 93.9%         | $0.016807 |
| down: cheap | 100.0%       | 383/400  | 0      | 95        | 1.69              | 13                  | 94.0%         | $0.017596 |
```

Fewer requests are answered with `cheap` down because the backup model costs more, so the
`team-c` budget runs out sooner (those are 402s, not failures).

## How it works

```mermaid
flowchart LR
    C[Client] -->|POST /v1/chat/completions| A[auth: API key]
    A --> L[limits: req/min, tokens/min, USD budget]
    L --> K{cache: exact, then semantic}
    K -->|hit| R[response]
    K -->|miss| RT[router: model for 'auto']
    RT --> RS[resilience: retry + breaker]
    RS --> P1[primary provider]
    RS -.fallback.-> P2[backup provider]
    P1 --> AC[accounting: cost + usage log]
    P2 --> AC
    AC --> R
```

| Stage | Built-in implementations | Picked by |
|---|---|---|
| `provider` | `fake` (echo, fixed, oracle; latency and failure knobs), `openai_compat` (OpenAI, vLLM, Ollama, LiteLLM over httpx) | `providers.<name>.impl` |
| `router` | `static`, `rules` (prompt length, keywords) | `router.impl` |
| resilience | retries with full-jitter backoff, per-provider circuit breaker, ordered fallback, timeout | `resilience:` |
| cache | exact cache + semantic cache over an `embedder` (`hashing`) and a `store` (`memory`), namespaced by tenant and requested model | `cache:` |
| limits | API keys, token buckets for requests/min and tokens/min, USD budget per key, in memory | `limits:` |
| accounting | dated pricing YAML, one usage record per request | `pricing:`, `usage.impl` (`jsonl`, `memory`, `none`) |

Details, including error codes and the replay clock: [docs/architecture.md](docs/architecture.md).

## Quick start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/) and make.

```bash
git clone git@github.com:MAJIIDMN/gatewaykit.git
cd gatewaykit
make setup
make test
```

```text
70 passed in 0.71s
```

Replay the toy traffic and the provider-outage test:

```bash
make eval
make chaos
```

Reports land in `runs/replay/report.md` and `runs/chaos/report.md`, with per-request rows and a
`summary.json` next to them.

## Serve it

```bash
make serve PORT=18000
```

In a second terminal, call it like the OpenAI API. `auto` lets the router choose; `small` and
`large` pick a model directly:

```bash
curl -s http://127.0.0.1:18000/v1/chat/completions \
  -H 'Authorization: Bearer demo-key-team-a' \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is the capital of France?"}],"metadata":{"expected":"Paris"}}'
```

```text
{"id":"chatcmpl-3e4be861da294c34","object":"chat.completion","created":1797889111,"model":"small","choices":[{"index":0,"message":{"role":"assistant","content":"Paris"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":2,"total_tokens":10}}
```

The response headers say what happened: `x-gatewaykit-model: small`, `x-gatewaykit-provider:
cheap`, `x-gatewaykit-cache: miss`, `x-gatewaykit-fallback: false`, `x-gatewaykit-cost-usd`. Each
request appends one line to `runs/toy/usage.jsonl`. `GET /v1/models` lists the models and
`GET /healthz` shows each provider's breaker state. The `metadata.expected` field only matters to
the fake oracle provider.

Errors use the OpenAI error object: 401 `invalid_api_key`, 404 `model_not_found`, 429
`rate_limit_exceeded` with `Retry-After`, 402 `insufficient_quota` when a key's budget is spent,
503 when every provider in the chain failed.

## Use it in a project

1. Copy `configs/toy.yaml` and point `providers` at real upstreams. Keys stay in environment
   variables; the config only names them:

   ```yaml
   providers:
     openai: {impl: openai_compat, base_url: https://api.openai.com/v1, api_key_env: OPENAI_API_KEY}
     local: {impl: openai_compat, base_url: http://localhost:11434/v1}
   limits:
     keys:
       - {tenant: search-team, key_env: GATEWAY_KEY_SEARCH, requests_per_min: 600, budget_usd: 50}
   ```

2. Add a stage of your own by registering it in a module and listing that module under
   `plugins:`:

   ```python
   # myproject/providers.py
   from pydantic import BaseModel

   from gatewaykit.core.registry import PROVIDERS
   from gatewaykit.core.schemas import ProviderResult


   class Params(BaseModel):
       prefix: str = ">> "


   class ShoutProvider:
       def __init__(self, params: Params):
           self.prefix = params.prefix

       async def complete(self, request, model):
           text = self.prefix + request.last_user_text().upper()
           return ProviderResult(text, prompt_tokens=1, completion_tokens=1)


   @PROVIDERS.register("shout", Params)
   def shout(params: Params, **_):
       """Upper-cases the last user message."""
       return ShoutProvider(params)
   ```

   ```yaml
   plugins: [myproject.providers]
   providers:
     loud: {impl: shout, prefix: "!! "}
   ```

   The same pattern works for `ROUTERS`, `EMBEDDERS`, `STORES` and `USAGE_SINKS`;
   `gatewaykit stages` lists what is registered.

3. Build a traffic file from your own logs in the format of `evals/traffic/toy.jsonl` and run
   `gatewaykit replay` with your configs to compare cost and cache behaviour before you deploy.

## Configuration

`configs/toy.yaml` is the reference. A config can start with `extends: other.yaml` and list only
what changes (`configs/strong_only.yaml` is four lines). Any value can be overridden at serve
time with `-o key.path=value`.

| Key | Meaning |
|---|---|
| `providers` | name -> `{impl, ...params}` |
| `models` | public model name -> ordered `targets` (`provider`, upstream `model`); later targets are fallbacks |
| `router_alias`, `router` | requested model name that triggers the router (default `auto`) and the router stage |
| `resilience` | `max_retries`, `backoff_base_s`, `backoff_max_s`, `timeout_s`, `breaker.failure_threshold`, `breaker.recovery_s` |
| `cache` | `exact: bool`, `semantic: {threshold, embedder, store}` or `null` |
| `limits` | `require_key`, `keys: [{tenant, key or key_env, requests_per_min, tokens_per_min, budget_usd}]` |
| `pricing` | path to a pricing YAML (`as_of`, USD per million tokens per upstream model) or the same inline |
| `usage` | usage sink stage, e.g. `{impl: jsonl, path: runs/usage.jsonl}` |

## Data

`evals/traffic/toy.jsonl` is synthetic and written by `scripts/make_traffic.py` with a fixed seed
(`make traffic` regenerates it; a test checks that the committed file matches). See
[evals/traffic/README.md](evals/traffic/README.md) for the fields. The prices in
`configs/pricing.yaml` belong to the fake models and are illustrative.

## Repository layout

```text
configs/        toy.yaml, strong_only.yaml, router_nocache.yaml, pricing.yaml
docs/           architecture.md
evals/traffic/  toy.jsonl (400 labelled requests) + README
scripts/        make_traffic.py
src/gatewaykit/ core/ (schemas, stage protocols, registry), providers/, cache/,
                routers.py, resilience.py, limits.py, accounting.py, gateway.py,
                api.py, replay.py, report.py, cli.py, config.py
tests/          unit/ and integration/
```

## Development

```bash
make lint
make format
make hooks
```

`make hooks` installs the pre-commit hooks (ruff, whitespace, private-key check). CI runs lint,
tests, `make eval` and `make chaos` on every push. Questions, bugs and new providers: open an
issue or a pull request on GitHub; a new stage needs a test next to the existing ones in
`tests/unit/`.

## Limitations

- No streaming yet: `stream: true` returns a 400.
- Limits, budgets and the cache live in process memory; they reset on restart and are not shared
  between workers.
- The hashing embedder is lexical. It misses paraphrases with different words and needs a high
  threshold to avoid false hits; a sentence-embedding model would do better.
- Token counts for the fake provider and for upstreams that omit `usage` are estimated at four
  characters per token.
- A budget is checked before a call and charged after, so the last request can overshoot it by
  its own cost.
- The cache ignores `temperature`, apart from the exact-match key including it.

## Roadmap

Not built yet, in planned order:

- SSE streaming, with fallback allowed only before the first chunk is sent.
- `classifier` router (hashed features + logistic regression) with `gatewaykit router train|eval`
  on a held-out split.
- SQLite persistence for limits and usage; `GET /v1/usage` per key.
- `/metrics` in Prometheus format.
- Redis store and limiter, Postgres usage sink, sentence-transformers embedder as optional extras.
- HTTP load test with httpx for gateway overhead over the network; PII masking hook; a LiteLLM
  comparison note.

## Projects built on it

None yet. Planned: ai-gateway-routing-caching, ai-api-platform, llm-observability-dashboard.

## License

MIT, see [LICENSE](LICENSE). The toy traffic file and generator are original and under the same
license.
