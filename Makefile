VENV := $(HOME)/lec-venv
PYTHON := $(VENV)/bin/python3

.PHONY: install fetch run all

install:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

fetch:
	$(PYTHON) src/fetch_corpus.py

run:
	$(PYTHON) src/eval.py

all: fetch run
