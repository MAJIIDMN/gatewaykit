# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
CONFIG ?= configs/toy.yaml

PORT ?= 8000

.PHONY: setup hooks test lint format serve stages clean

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

serve:            ## OpenAI-compatible API on 127.0.0.1:$(PORT)
	$(RUN) gatewaykit serve -c $(CONFIG) --port $(PORT)

stages:
	$(RUN) gatewaykit stages

clean:            ## remove replay outputs
	rm -rf runs
