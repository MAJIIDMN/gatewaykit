# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync
CONFIG ?= configs/toy.yaml

.PHONY: setup hooks test lint format stages clean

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

stages:
	$(RUN) gatewaykit stages

clean:            ## remove replay outputs
	rm -rf runs
