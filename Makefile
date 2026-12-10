PYTHON ?= python

.PHONY: install lint format typecheck test check

install:
	$(PYTHON) -m pip install -e ".[train,dev]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy

test:
	pytest

check: lint typecheck test
