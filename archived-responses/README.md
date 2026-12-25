# Replay Multi-IF scoring on archived Qwen-Plus responses

This checks [EvalScope PR #2687](https://github.com/modelscope/evalscope/pull/2687) on [64 Chinese and 64 English conversations](https://github.com/modenicheng/llm_eval_evalscope/tree/8815215193b8ed13717ec47e1aaf1055b86f6aad/data_process/eval_result/predictions/qwen-plus). We deliberately make the English sentence tokenizer unavailable in one condition. Nothing here establishes whether that resource was present in the original run.

## Prepare a clean directory

Start in a new directory containing only `replay_multi_if_predictions.py`. Use one POSIX shell with Git, curl and Python 3.12. The reference run used CPython 3.12.16. Setup needs network access.

```sh
set -eu
base=b460abfaed70716c7fd43736e4809750f232728c
fix=fdc5e79d901d71925ca1bc03f58afe3a495a9c88
git init -q evalscope
git -C evalscope fetch --depth=1 https://github.com/modelscope/evalscope.git "$base" "$fix"
git -C evalscope checkout -q --detach "$base"
data=https://huggingface.co/datasets/facebook/Multi-IF/resolve/0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa
archive=https://raw.githubusercontent.com/modenicheng/llm_eval_evalscope/8815215193b8ed13717ec47e1aaf1055b86f6aad
curl -fsSL "$data/multiIF_20241018.csv" -o multi-if.csv
for lang in Chinese English; do
    curl -fsSL "$archive/data_process/eval_result/predictions/qwen-plus/multi_if_${lang}.jsonl" -o "multi_if_${lang}.jsonl"
done
mkdir -p empty-nltk

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e './evalscope[multi_if]' \
    nltk==3.10.4 emoji==2.16.0 langdetect==1.0.9 pythainlp==5.4.1 \
    modelscope==1.40.3 pydantic==2.14.4 transformers==5.27.1 \
    datasets==4.1.1 numpy==2.5.5 pandas==3.1.2

nltk_rev=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
curl -fsSL "https://raw.githubusercontent.com/nltk/nltk_data/$nltk_rev/packages/tokenizers/punkt_tab.zip" -o punkt_tab.zip
python - <<'PY'
import hashlib
import pathlib
import zipfile

path = pathlib.Path("punkt_tab.zip")
if hashlib.sha256(path.read_bytes()).hexdigest() != "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106":
    raise SystemExit("Unexpected punkt_tab archive")
with zipfile.ZipFile(path) as z:
    for item in z.namelist():
        if item.startswith("punkt_tab/english/"):
            z.extract(item, "nltk-data/tokenizers")
PY
```

## Replay offline

Each process uses only the NLTK directory passed to it. The script checks SHA-256 hashes of the CSV, both JSONL files and the English tokenizer files when present. It uniquely matches each conversation to [Multi-IF](https://huggingface.co/datasets/facebook/Multi-IF/tree/0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa) by language, prompts, instructions and parameters, rebuilds all 384 user turns, and checks all assistant replies against the archive’s step records. It passes the replies as text through EvalScope’s adapter, aggregation and execution tracker. No model, API key or inference is needed.

```sh
export PYTHONPATH="$PWD/evalscope"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 MODELSCOPE_OFFLINE=1
for rev in "$base" "$fix"; do
    git -C evalscope checkout -q --detach "$rev"
    git -C evalscope rev-parse HEAD
    python replay_multi_if_predictions.py multi-if.csv . empty-nltk
    python replay_multi_if_predictions.py multi-if.csv . nltk-data
done
```

## Expected results

| English tokenizer | Adapter | Tracker succeeded | Tracker errored | Incomplete | Strict final-turn passes / scored |
|---|---|---:|---:|---|---:|
| Missing | v1.2 | 128 | 0 | False | 75/111 |
| Missing | v1.3 | 111 | 17 | True | 75/111 |
| Present | Both | 128 | 0 | False | 83/128 |

All 17 empty scores are English. The patch marks each as excluded and explains the missing `punkt_tab` resource. Chinese stays at 39/64. English scores 36/47 with the missing resource and 44/64 with it present. These are counts for this archive subset. The denominators differ across conditions.

The SHA-256 of the ordered metric dictionaries, including empty dictionaries, agrees across revisions in each condition.

| Tokenizer | SHA-256 |
|---|---|
| Missing | `82e2f55e168f14f2ff27c52749cf041900e7ac3fbdc75cc39ea3a54c338e4f8b` |
| Present | `2a45bd681a4e7ae86607330a558e9cbff61fac5eae1af909cab177ed0f6c01bb` |

Prepared with Codex.
