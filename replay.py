"""Replay Multi-IF scoring and execution accounting with a fixed response.

Install EvalScope at the revision to check with python -m pip install -e '.[multi_if]'.
Cache the pinned public CSV once, then run with and without NLTK punkt_tab.

    rev=0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa
    repo=https://huggingface.co/datasets/facebook/Multi-IF/resolve
    curl -fsSL "$repo/$rev/multiIF_20241018.csv" -o multi-if.csv
    mkdir -p empty-nltk
    python replay.py multi-if.csv empty-nltk
    python replay.py multi-if.csv /path/to/nltk_data

Pass the directory containing tokenizers/punkt_tab for the last command.
No inference is performed. Scores describe the mock reply only.
"""

import argparse
import csv
import hashlib
import json
import logging
import random
from collections import Counter
from pathlib import Path

import nltk
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.evaluator.execution_tracker import ExecutionTracker

from evalscope import TaskConfig

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("data", type=Path)
parser.add_argument("nltk_data", type=Path)
args = parser.parse_args()
expected = "6c588af031fe67b17c535b9ba0ccc14a1b9d77b4faf88c294f83aaa5a3000018"
if hashlib.sha256(args.data.read_bytes()).hexdigest() != expected:
    parser.error("Expected the pinned Multi-IF CSV.")
if not args.nltk_data.is_dir():
    parser.error("Supply an existing NLTK data directory.")

logging.disable(logging.CRITICAL)
random.seed(42)
nltk.data.path[:] = [str(args.nltk_data.resolve())]
config = TaskConfig(datasets=["multi_if"], model="mock", eval_type="mock_llm")
adapter = get_benchmark("multi_if", config)
print("Multi-IF", adapter.benchmark_meta.evaluation_version, "NLTK", nltk.__version__)
output = ModelOutput.from_content(model="mock", content="A bird, at dawn.")
samples = []
scores = []
with args.data.open(encoding="utf-8", newline="") as csv_file:
    for idx, record in enumerate(csv.DictReader(csv_file)):
        sample = adapter.record_to_sample(record)
        sample.id = sample.group_id = idx
        for turn in range(3):
            if not record[f"turn_{turn + 1}_prompt"]:
                break
            adapter.on_turn_complete(sample, turn, output, [])
        state = TaskState(model="mock", sample=sample, output=output, completed=True)
        scores.append(adapter.calculate_metrics(state))
        samples.append(sample)

summary = ExecutionTracker().summarize({"all": samples}, {"all": scores})
assert summary.requested == 4501
print("Succeeded", summary.succeeded, "errored", summary.errored, "incomplete", summary.incomplete)
print(
    "Status and presence of scores",
    Counter((s.score.status.value, bool(s.score.value)) for s in scores),
)
print(
    "Excluded with punkt_tab explanation",
    sum("punkt_tab" in (s.score.explanation or "") for s in scores),
)
values = json.dumps([s.score.value for s in scores], sort_keys=True).encode()
print("Metric values SHA-256", hashlib.sha256(values).hexdigest())
