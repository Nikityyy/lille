import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import lm_eval
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "huggingface")]
from model_hf import LilleForCausalLM

LILLE = "Nikity/lille-130m-base"
LILLE_REVISION = "d2c0511e93911de005498293d4f5b0c18db8d1fe"

FSIQ_URL = (
    "https://huggingface.co/datasets/ibm-research/FailureSensorIQ/resolve/"
    "5f9a736201916597345285bb6e712e3b8f4f0cfe/failuresensoriq_standard/all.jsonl"
)
FSIQ_SHA256 = "bdc032ab8d73d136372c9ae69276360eb3d85af4d8bfd72ac43bd40d05267898"
DIQ_URL = "https://www.kaggle.com/api/v1/datasets/download/devindesilva1710/diagnosticiq-paper-rules"
DIQ_FILE = "datasets/DiagnosticIQ/data.jsonl"
DIQ_SHA256 = "88394309603593d2f418390510b3087546a91d083a9aca6315266b5d96b01c3f"

LETTERS = (
    "Question: {{question.strip()}}\n"
    "{% for o in options %}{{option_ids[loop.index0]}}. {{o}}\n{% endfor %}"
    "Answer:"
)
TEXT = "Question: {{question.strip()}}\nAnswer:"


def download(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    fsiq, diq = data_dir / "failuresensoriq.jsonl", data_dir / "diagnosticiq.jsonl"
    if not fsiq.exists():
        urllib.request.urlretrieve(FSIQ_URL, fsiq)
    if not diq.exists():
        archive, _ = urllib.request.urlretrieve(DIQ_URL)
        with zipfile.ZipFile(archive) as z:
            diq.write_bytes(z.read(DIQ_FILE))
    for path, expected in ((fsiq, FSIQ_SHA256), (diq, DIQ_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            sys.exit(f"{path} is not the version I tested")
    return fsiq, diq


def task(name, path, letters):
    return {
        "task": name,
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": path.as_posix()}},
        "test_split": "test",
        "output_type": "multiple_choice",
        "num_fewshot": 0,
        "doc_to_text": LETTERS if letters else TEXT,
        "doc_to_choice": "option_ids" if letters else "options",
        "doc_to_target": "{{correct.index(True)}}",
        "metric_list": [{"metric": "acc"}] + ([] if letters else [{"metric": "acc_norm"}]),
    }


def summarize(samples):
    mean = lambda values: sum(values) / len(values)
    by_asset, picks = defaultdict(list), defaultdict(int)
    for s in samples:
        doc = s["doc"]
        by_asset[doc.get("asset_type") or doc["asset_name"]].append(s["acc"])
        scores = [float(r[0]) for r in s["filtered_resps"]]
        picks[doc["option_ids"][scores.index(max(scores))]] += 1
    result = {
        "questions": len(samples),
        "accuracy": mean([s["acc"] for s in samples]),
        "accuracy_macro_by_asset": mean([mean(v) for v in by_asset.values()]),
        "guessing": mean([1 / len(s["doc"]["options"]) for s in samples]),
        "picks": dict(sorted(picks.items())),
    }
    if "acc_norm" in samples[0]:
        result["accuracy_length_normalized"] = mean([s["acc_norm"] for s in samples])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions of each task")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()

    fsiq, diq = download(HERE / "data")
    model = LilleForCausalLM.from_pretrained(LILLE, revision=LILLE_REVISION, torch_dtype=torch.float32)
    model.to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(LILLE, revision=LILLE_REVISION)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size, max_length=512)

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[
            task("failuresensoriq_letters", fsiq, True),
            task("failuresensoriq_text", fsiq, False),
            task("diagnosticiq_letters", diq, True),
        ],
        task_manager=TaskManager(include_defaults=False),
        limit=args.limit,
        bootstrap_iters=0,
    )
    summary = {name: summarize(samples) for name, samples in results["samples"].items()}
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
