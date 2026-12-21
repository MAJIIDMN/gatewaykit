# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
CONFIG ?= configs/toy.yaml
TRAFFIC ?= evals/traffic/toy.jsonl
DOWN ?= cheap

PORT ?= 8000

.PHONY: setup hooks test lint format traffic eval chaos router loadtest serve stages clean

setup:            ## core + dev tools; enough for tests and the offline demo
	uv sync

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests scripts
	$(RUN) ruff format --check src tests scripts

format:
	$(RUN) ruff check --fix src tests scripts
	$(RUN) ruff format src tests scripts

traffic:          ## regenerate the toy traffic file (fixed seed)
	$(RUN) python scripts/make_traffic.py --out $(TRAFFIC)

eval:             ## replay TRAFFIC: always-strong vs router vs router+cache, plus a cache-threshold sweep
	$(RUN) gatewaykit replay $(TRAFFIC) -c configs/strong_only.yaml -c configs/router_nocache.yaml -c $(CONFIG)

chaos:            ## replay TRAFFIC with provider $(DOWN) failing every call
	$(RUN) gatewaykit chaos $(TRAFFIC) -c $(CONFIG) --down $(DOWN)

router:           ## train the classifier router on TRAFFIC, score it on held-out groups
	$(RUN) gatewaykit router train $(TRAFFIC)
	$(RUN) gatewaykit router eval $(TRAFFIC)

loadtest:         ## HTTP latency of the gateway itself: zero-latency fakes, 500 requests, 10 at a time
	$(RUN) python scripts/loadtest.py -c configs/loadtest.yaml --port 18433 -n 500 --concurrency 10

serve:            ## OpenAI-compatible API on 127.0.0.1:$(PORT)
	$(RUN) gatewaykit serve -c $(CONFIG) --port $(PORT)

stages:
	$(RUN) gatewaykit stages

clean:            ## remove replay outputs
	rm -rf runs
