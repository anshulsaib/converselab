.PHONY: install run test smoke eval-retrieval eval-stt eval-conv eval report

install:
	python3.11 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements-dev.txt

run:
	uvicorn converselab.main:app --reload --port 8000

test:
	pytest

smoke:
	python scripts/smoke_test.py

eval-retrieval:
	python -m evaluation.run_retrieval_eval --backend both

eval-stt:
	python -m evaluation.make_synthetic_audio --engine edge
	python -m evaluation.run_stt_eval --audio-dir evaluation/data/audio/edge --model small

eval-conv:
	python -m evaluation.run_conversation_eval
	python -m evaluation.run_conversation_eval --voice

report:
	python -m evaluation.make_report

eval: eval-retrieval eval-stt eval-conv report
