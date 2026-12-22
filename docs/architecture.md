# Architecture

gatewaykit is one async pipeline (`gatewaykit.gateway.Gateway`) wrapped by a FastAPI app
(`gatewaykit.api`) and by an offline replayer (`gatewaykit.replay`). The HTTP layer and the
replayer call the same `Gateway.handle(request, api_key)`, so a replay measures the code that
serves traffic. Streaming requests go through `Gateway.stream`, which shares every step up to the
upstream call.

## Request path

1. **Auth** (`limits.Limiter.authenticate`): the `Authorization: Bearer` key maps to a tenant.
   Missing or unknown key: 401 `invalid_api_key`. With `require_key: false`, requests without a
   key run as tenant `anonymous` with no limits.
2. **Redaction** (optional `redactor` stage): message text is rewritten before anything else
   reads it, so the cache, the usage log and the upstream only see `[EMAIL]`, `[CARD]` and so
   on. Two prompts that differ only in masked values share a cache entry.
3. **Model resolution**: a configured model name is used as is; the `router_alias` (default
   `auto`) asks the router; anything else is 404 `model_not_found`.
4. **Limits** (`Limiter.admit`): budget first (402 `insufficient_quota` once `spent_usd >=
   budget_usd`), then the request bucket and the token bucket (429 `rate_limit_exceeded` with
   `Retry-After`). The prompt is estimated at four characters per token; completion tokens are
   charged after the call, so the token bucket can go below zero and the next request waits.
5. **Cache** (`cache.response_cache.ResponseCache`): exact lookup on a hash of the messages,
   temperature and max_tokens, then semantic lookup (embed the prompt, best cosine in the store,
   hit when score >= threshold). Both are keyed by namespace = (tenant, requested model). A tenant
   never searches another tenant's namespace, which the tests check for exact and semantic hits.
   Hits cost nothing and still count against the request rate limit. The exact cache keeps at
   most `exact_max_entries` and evicts the least recently used; stores receive JSON-serializable
   payloads, so the `redis` store can share semantic entries between replicas.
6. **Resilient call** (`resilience.ResilientCaller`): targets of the chosen model are tried in
   order. Per target, up to `max_retries` retries with full-jitter backoff
   (`uniform(0, min(cap, base * 2**retry))`). Timeouts, 429 and 5xx are retryable; other 4xx move
   straight to the next target. Each provider has a circuit breaker: `failure_threshold`
   consecutive retryable failures open it, an open breaker skips the provider without calling it,
   and after `recovery_s` one half-open probe decides between closed and open again.
7. **Accounting** (`accounting.request_cost`): cost = prompt and completion tokens times the
   per-million prices of the upstream model in the pricing table. A model without a price costs
   0 and its usage record gets `extra.unpriced = true`; prices are never guessed.
8. **Usage record**: every request that passed auth writes one `UsageRecord` (tenant, requested
   and resolved model, provider, upstream model, tokens, cost, latency, cache result, fallback
   used, attempts, status, error code) to the configured sink, feeds the `/metrics` counters and
   is logged as one JSON line on the `gatewaykit.access` logger.

## Streaming

`ResilientCaller.open_stream` runs the same retry, breaker and fallback loop as a normal call,
but a target counts as successful only once it has produced its first delta. From then on the
gateway is committed to that target: the client already holds part of the answer, so a later
failure records a breaker failure, ends the stream with an error event (`stream_interrupted`)
and logs status 502. Providers without a `stream` method are streamed as one chunk from
`complete`. Errors before the first delta (auth, limits, every target down) are still plain JSON
responses with their status code. Cost, token charges and the cache entry are settled when the
stream ends; a client that disconnects is logged as 499 and its upstream stream is closed.

## Budgets across restarts

Usage sinks that can read their records back (`memory`, `jsonl`, `sqlite`, `postgres`)
implement `totals(tenant)`. At startup the limiter seeds each key's spend from it, and
`GET /v1/usage` returns the same totals to the key's owner. The usage log is the only store of
spend, so it cannot drift from the budget. Token buckets are not persisted: they cover one
minute and start full.

## Stages and registries

`gatewaykit.core.registry` holds one registry per stage kind: `PROVIDERS`, `ROUTERS`,
`EMBEDDERS`, `STORES`, `USAGE_SINKS`, `REDACTORS`. An implementation registers a factory with a pydantic
params model; YAML `{impl: name, ...params}` is validated against that model, so a typo in a
param fails at load time. The protocols are in `gatewaykit.core.stages`:

| Protocol | Method |
|---|---|
| `Provider` | `async complete(request, model) -> ProviderResult`, raises `ProviderError(status, retryable)` |
| `StreamingProvider` | optional `stream(request, model)`: async iterator of `StreamDelta` |
| `Router` | `route(request) -> model name` (optional `models` set, checked against the config) |
| `Embedder` | `embed(text) -> list[float]`, L2-normalized |
| `VectorStore` | `search(namespace, vector) -> (score, payload) or None`, `add(namespace, vector, payload)` |
| `UsageSink` | `write(record)` |
| `UsageLedger` | `UsageSink` plus `totals(tenant) -> UsageTotals` |
| `Redactor` | `redact(text) -> text` |

Resilience, limits and the cache orchestration are plain classes configured by YAML sections;
they are not registries because a project changes their parameters, not their algorithm. A
shared limiter (Redis) is the first candidate to become a stage.

## Time

The limiter, the token buckets and the circuit breakers read an injected `clock`
(`time.monotonic` when serving). The replayer sets the clock to each traffic line's `t` and
replaces the backoff sleep with a no-op, so minutes of traffic replay in under a second with
the same rate-limit and breaker behaviour every run. Latency in usage records is always real
`perf_counter` time.

## Fake provider and the quality proxy

`fake` in `oracle` mode answers `metadata.expected` when a hash of (seed, prompt) falls below
its solve rate for `metadata.difficulty`, otherwise `unsure (<model>)`. The toy config gives the
cheap provider 95% on easy and 40% on hard prompts, the strong one 98% and 92%, the backup 90%
and 60%. The replay's quality proxy is the share of answered requests whose text equals the
label. The same prompt always gets the same answer from the same provider, so numbers are
reproducible.

## Classifier router

`gatewaykit router train DATA` fits a logistic regression with numpy (full batch, zero
initialization, so the same data gives the same model) on the `hashing` embedder's vector plus
the log of the prompt length. Lines are split by a hash of their `group` field (falling back to
`id`), so paraphrases of one question never sit on both sides. The model file stores the split
share and seed, and `router eval` rebuilds the same split and reports the held-out part only.

## Replay and chaos

`gatewaykit replay TRAFFIC -c A -c B ...` runs each config over the traffic with usage kept in
memory and reports cost (and cost relative to the first config), quality proxy, cache hits and
false hits (a hit stored for another `group`, or with another label when lines have no group), the share of upstream
calls sent to the strong model, and in-process latency. `--thresholds` re-runs the last config
with other semantic thresholds.

`gatewaykit chaos TRAFFIC -c CONFIG --down NAME` runs the traffic twice: as configured, and with
the named fake providers failing every call. Availability excludes 402/429 rejections, which are
limit decisions, not failures.

`gatewaykit loadtest` (`make loadtest`, module `gatewaykit.loadtest`) measures the HTTP side instead: it starts `gatewaykit
serve` with zero-latency fakes, sends unique prompts with httpx at a chosen concurrency and
reports throughput and p50/p95/max latency.
