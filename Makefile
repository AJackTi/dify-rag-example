PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup test demo-offline datasets conversations

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

test:
	$(PYTEST) -v

demo-offline:
	$(PYTHON) -m dify_rag demo-offline

datasets:
	$(PYTHON) -m dify_rag datasets

conversations:
	$(PYTHON) -m dify_rag conversations
