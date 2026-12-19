import json
import hashlib
import argparse

from pathlib import Path
from .evaluate import PROJECT_DIR

EVAL_DIR = PROJECT_DIR / "data" / "processed" / "eval"
OUT_PATH = PROJECT_DIR / "results" / "contamination.json"

def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

def load_eval_ids(eval_dir: Path) -> dict[str, set[str]]:
    sets = {}
    for path in sorted(eval_dir.glob("*.jsonl")):
        with path.open(encoding = "utf-8") as f:
            sets[path.stem] = {json.loads(line)["prompt_id"] for line in f}

    return sets

def first_user_prompt(record: dict) -> str | None:
    for message in record.get("messages", []):
        if message.get("role") == "user":
            return message.get("content")

    return None

def main():
    parser = argparse.ArgumentParser(description = "Check evaluation prompts against the training data.")
    parser.add_argument("--train-dir", type = Path, required = True)
    parser.add_argument("--eval-dir", type = Path, default = EVAL_DIR)
    parser.add_argument("--out", type = Path, default = OUT_PATH)
    args = parser.parse_args()

    eval_sets = load_eval_ids(eval_dir = args.eval_dir)
    all_ids = set().union(*eval_sets.values())

    report = {}
    for path in sorted(args.train_dir.glob("*/*.jsonl")):
        seen = 0
        found: set[str] = set()
        with path.open(encoding = "utf-8") as f:
            for line in f:
                prompt = first_user_prompt(record = json.loads(line))
                if prompt is None:
                    continue
                seen += 1
                digest = prompt_hash(prompt = prompt)
                if digest in all_ids:
                    found.add(digest)

        report[f"{path.parent.name}/{path.name}"] = {
            "train_prompts": seen,
            "eval_prompts_found": len(found),
            "by_eval_set": {name: len(ids & found) for name, ids in eval_sets.items() if ids & found}
        }
        print(f"{path.parent.name}/{path.name}: {seen} training prompts, {len(found)} in the eval sets", flush = True)

    args.out.parent.mkdir(parents = True, exist_ok = True)
    with args.out.open("w", encoding = "utf-8") as f:
        json.dump(report, f, indent = 2)

if __name__ == "__main__":
    main()