"""Offline EvalScope Multi-IF replay using public archived Qwen-Plus responses.

See the adjacent README for pinned inputs and dependency versions. In separate
Python processes, point NLTK at an empty directory and a populated one:
    python replay_multi_if_predictions.py multi-if.csv . empty-nltk
    python replay_multi_if_predictions.py multi-if.csv . nltk-data
No model is loaded and responses are treated only as text.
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
from evalscope import TaskConfig
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageAssistant
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.evaluator.execution_tracker import ExecutionTracker

DIGESTS = {
    "Chinese": "2ff385407258af38a96d27133b31f26837747679cffa88a05fcebe11b6b708d4",
    "English": "e0ee35fbbfa2ec883d495dd1c5f52bb256d0eaa12a2d6f144f0e41f39c3f1716",
}
DATA = "6c588af031fe67b17c535b9ba0ccc14a1b9d77b4faf88c294f83aaa5a3000018"


def verify_punkt(root):
    folder = root / "tokenizers" / "punkt_tab" / "english"
    if not folder.is_dir():
        if any(root.iterdir()):
            raise ValueError("Use an empty folder or unpack punkt_tab into the data folder.")
        return "absent"
    names = ("abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt")
    data = b"".join((folder / name).read_bytes() for name in names)
    if (
        hashlib.sha256(data).hexdigest()
        != "87b7437941fb4df13edcd8cad64ff370f548f8c3e9503a795e05bef42bf34bdc"
    ):
        raise ValueError("Unexpected punkt_tab English data")
    return "available"


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {path}")
    return raw.decode("utf-8")


def key(row):
    # Require all prompts, instruction lists and check parameters to match.
    return (
        row["language"],
        *(
            row[f"turn_{turn}_{field}"]
            for turn in (1, 2, 3)
            for field in ("prompt", "instruction_id_list", "kwargs")
        ),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("archives", type=Path)
    parser.add_argument("nltk_data", type=Path)
    args = parser.parse_args()
    if not args.nltk_data.is_dir():
        parser.error("Supply an existing NLTK data directory")
    if not __debug__:
        parser.error("Use standard Python so conversation-alignment assertions run.")
    mode = verify_punkt(args.nltk_data)
    logging.disable(logging.CRITICAL)
    nltk.data.path[:] = [str(args.nltk_data.resolve())]
    random.seed(42)
    records = list(csv.DictReader(checked(args.csv, DATA).splitlines(keepends=True)))
    matches = Counter(map(key, records))
    by_prompt = {key(row): row for row in records}
    config = TaskConfig(datasets=["multi_if"], model="mock", eval_type="mock_llm")
    adapter = get_benchmark("multi_if", config)
    print(
        "Multi-IF",
        adapter.benchmark_meta.evaluation_version,
        "NLTK",
        nltk.__version__,
        "punkt_tab",
        mode,
    )
    all_samples, all_reviews = {}, {}
    for language, digest in DIGESTS.items():
        path = args.archives / f"multi_if_{language}.jsonl"
        samples, reviews = [], []
        used = set()
        for line in checked(path, digest).splitlines():
            archived = json.loads(line)
            identifier = key(archived["metadata"])
            assert identifier[0] == language and matches[identifier] == 1 and identifier not in used
            used.add(identifier)
            assert archived["model"] == "qwen-plus"
            sample = adapter.record_to_sample(by_prompt[identifier].copy())
            sample.id = sample.group_id = len(samples)
            messages = archived["messages"]
            assert [m["role"] for m in messages] == ["user", "assistant"] * 3
            history = []
            for turn in range(3):
                prompt = adapter.build_turn_prompt(sample, history, turn)
                assert prompt.content == messages[2 * turn]["content"]
                text = messages[2 * turn + 1]["content"]
                assert text == archived["metadata"]["step_record"][str(turn + 1)]["response"]
                history.extend([prompt, ChatMessageAssistant(content=text)])
                output = ModelOutput.from_content("qwen-plus", text)
                adapter.on_turn_complete(sample, turn, output, history)
            state = TaskState(model="qwen-plus", sample=sample, output=output, completed=True)
            reviews.append(adapter.calculate_metrics(state))
            samples.append(sample)
        assert len(samples) == 64
        all_samples[language], all_reviews[language] = samples, reviews
        counts = Counter((r.score.status.value, "scored" if r.score.value else "empty") for r in reviews)
        print(language, dict(counts))
        primary = next(
            a for a in adapter.aggregate_scores(reviews) if a.metric_name == "prompt_level_strict"
        )
        print("strict primary", primary.score, "n", primary.num)
    summary = ExecutionTracker().summarize(all_samples, all_reviews)
    print(
        "requested",
        summary.requested,
        "succeeded",
        summary.succeeded,
        "errored",
        summary.errored,
        "incomplete",
        summary.incomplete,
    )
    items = [r.score for subset in all_reviews.values() for r in subset]
    print("punkt_tab explanations", sum("punkt_tab" in (s.explanation or "") for s in items))
    print(
        "strict final-turn successes among scored",
        sum(s.value.get("turn_3_prompt_level_strict", 0) for s in items),
        "/",
        sum(bool(s.value) for s in items),
    )
    print(
        "metric values SHA-256",
        hashlib.sha256(json.dumps([s.value for s in items], sort_keys=True).encode()).hexdigest(),
    )


if __name__ == "__main__":
    main()
