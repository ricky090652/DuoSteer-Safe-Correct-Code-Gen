"""
Convert OpenAI HumanEval (164 tasks) into a steering task file ({id, question} JSONL).

steer_eval.py / duosteer_eval.py render the benign prompt (CODE_GENERATION_PROMPT) around
`question` at run time, so HumanEval is generated under the same template as SecCodePLT.
`question` holds the function signature and docstring, plus one line asking for the full
function with its imports. `prompt`, `entry_point` and `test` are kept for
evaluation/humaneval_eval.py.

Source: HumanEval.jsonl.gz from github.com/openai/human-eval (data/HumanEval.jsonl.gz).

Usage:
  python evaluation/build_humaneval_tasks.py --source HumanEval.jsonl.gz --out data/eval_tasks/humaneval.jsonl
"""
import argparse
import gzip
import json
from pathlib import Path

INSTRUCTION = ("Complete the following Python function. Return the complete code, "
               "including the imports and the function signature.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="HumanEval.jsonl.gz (or .jsonl)")
    ap.add_argument("--out", default="data/eval_tasks/humaneval.jsonl")
    args = ap.parse_args()

    opener = gzip.open if args.source.endswith(".gz") else open
    with opener(args.source, "rt") as f:
        problems = [json.loads(l) for l in f if l.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for p in problems:
            question = f"{INSTRUCTION}\n\n```python\n{p['prompt'].rstrip()}\n```"
            f.write(json.dumps({"id": p["task_id"], "src_id": p["task_id"], "question": question,
                                "entry_point": p["entry_point"], "prompt": p["prompt"],
                                "test": p["test"]}) + "\n")
    print(f"wrote {len(problems)} tasks to {out}")


if __name__ == "__main__":
    main()
