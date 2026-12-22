# Changelog

All notable changes to this project are documented in this file.
The format follows Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

## [0.1.4] - 2026-12-22

### Added
- `TokenBucket` can be saved with `state()` and resumed with `level=` and `at=`, so a project can
  keep rate limits in a store that several gateway processes share. A clock that steps back no
  longer drains a bucket.

### Fixed
- The `fake` provider honours `max_tokens`: it cuts the answer at that many estimated tokens and
  reports `finish_reason: "length"`, as real providers do.

## [0.1.3] - 2026-12-22

### Fixed
- Replay counts a cache hit as false when it was stored for another `group` (question), even if
  the labelled answers match; lines without `group` still compare answers. The summary adds
  `semantic_false_hit_rate` and the threshold table shows it as "of semantic hits", since exact
  hits cannot be false and diluted the old rate.

## [0.1.2] - 2026-12-22

### Changed
- The `sqlite` usage sink opens its file in WAL mode with `synchronous=NORMAL` (new param
  `synchronous`, default `NORMAL`). A commit per request with the old default fsync-ed every row
  and added about 9 ms to each request on a small VPS. Set `synchronous: FULL` for the old behaviour.

## [0.1.1] - 2026-12-22

### Added
- `gatewaykit router train` takes `--epochs`, `--learning-rate`, `--l2` and `--dim`, and records
  them in the model file. The defaults under-fit larger or noisier label sets.

### Changed
- The HTTP load test moved from `scripts/loadtest.py` into the package as `gatewaykit.loadtest`
  with a `gatewaykit loadtest` command, so projects that depend on gatewaykit can run it.

## [0.1.0] - 2026-12-22

First release.

### Added
- OpenAI-compatible API: `POST /v1/chat/completions` (JSON and server-sent events with
  `stream_options.include_usage`), `GET /v1/models`, `GET /v1/usage`, `GET /metrics`
  (Prometheus text) and `GET /healthz`.
- Stages picked by name in YAML, with a registry per kind and `plugins:` for your own:
  - providers: `fake` (offline echo, fixed or oracle answers with latency and failure knobs),
    `openai_compat` (OpenAI, vLLM, Ollama, LiteLLM) and `anthropic` (Messages API);
  - routers: `static`, `rules` (prompt length and keywords) and `classifier` (logistic
    regression on hashed features);
  - cache embedders `hashing` and `sentence_transformers`, stores `memory` and `redis`;
  - usage sinks `jsonl`, `sqlite`, `postgres`, `memory` and `none`;
  - redactor `regex` for emails, card numbers, IPv4 addresses, phone numbers and custom patterns.
- Resilience: retries with full-jitter backoff, a circuit breaker per provider, an ordered
  fallback chain and timeouts. Streams fall back only before their first chunk.
- Exact and semantic response cache, namespaced by tenant and requested model.
- Per-key auth, request and token rate limits, and USD budgets that survive a restart by summing
  spend from the usage log.
- Cost per request from a dated pricing file, one usage record per request, and a JSON access
  log line per request.
- CLI: `gatewaykit serve`, `replay`, `chaos`, `router train`, `router eval` and `stages`.
- Offline demo: a seeded generator for 400 labelled toy requests, and `make eval`, `make chaos`,
  `make router` and `make loadtest`.
- Optional extras: `postgres`, `redis` and `embeddings`.

[Unreleased]: https://github.com/MAJIIDMN/gatewaykit/compare/v0.1.4...HEAD
[0.1.4]: https://github.com/MAJIIDMN/gatewaykit/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/MAJIIDMN/gatewaykit/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/MAJIIDMN/gatewaykit/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/MAJIIDMN/gatewaykit/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/MAJIIDMN/gatewaykit/releases/tag/v0.1.0
