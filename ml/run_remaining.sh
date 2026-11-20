#!/bin/bash
# Runs the slow jobs one at a time (this laptop has ~7 GB RAM; the 7B model needs most of it).
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY=data_pipeline/.venv/Scripts/python.exe
echo "== LLM classifier, wide context";   $PY -m ml.treatment.classify --method llm
ollama stop qwen2.5:7b
echo "== retrieval, all systems";         $PY -m ml.retrieval.evaluate 2>&1 | grep -av Batches
echo "== Tool D on Bowers";               $PY -m ml.treatment.tool | head -c 3000
echo; echo "== keyword baseline";         $PY -m ml.treatment.classify --method keyword
echo "ALL DONE"
