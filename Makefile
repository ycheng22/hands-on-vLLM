.PHONY: help setup check lint format test serve bench data report clean

# Cross-platform venv isolation: if Windows created .venv/Scripts, use .venv-linux under Linux/WSL
ifeq ($(OS),Windows_NT)
  VENV_DIR ?= .venv
else
  ifneq ($(wildcard .venv/Scripts),)
    VENV_DIR ?= .venv-linux
  else
    VENV_DIR ?= .venv
  endif
endif
export UV_PROJECT_ENVIRONMENT ?= $(VENV_DIR)

# Default target
.DEFAULT_GOAL := help

help:
	@echo "TurboServe-8G Development Makefile"
	@echo "=================================="
	@echo "Targets:"
	@echo "  make setup       Install project and dependencies via uv"
	@echo "  make check       Run lint and test checks (CPU only)"
	@echo "  make lint        Run ruff linter and format check"
	@echo "  make format      Auto-format code with ruff"
	@echo "  make test        Run test suite with pytest"
	@echo "  make serve       Start vLLM serving engine (requires CONFIG=<path>)"
	@echo "  make bench       Run benchmark harness (requires EXP=<id>)"
	@echo "  make data        Generate synthetic travel documents"
	@echo "  make report      Generate analysis charts and summary report"
	@echo "  make clean       Remove temporary caches and build artifacts"

setup:
	uv sync --all-groups

check: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest tests/ -v

serve:
ifndef CONFIG
	$(error CONFIG is required. Usage: make serve CONFIG=configs/serve/b2_vllm_defaults.yaml)
endif
	uv run python -m app.serve --config $(CONFIG)

bench:
ifndef EXP
	$(error EXP is required. Usage: make bench EXP=B2)
endif
	uv run python -m bench.run --exp $(EXP)

data:
	uv run python -m scripts.generate_data

report:
	uv run python -m analysis.generate_report

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
