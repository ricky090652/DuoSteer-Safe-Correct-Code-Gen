"""
Convert HumanEval+ (EvalPlus) into a steering task file ({id, question} JSONL).

steer_eval.py / duosteer_eval.py render the benign prompt (CODE_GENERATION_PROMPT) around
`question` at run time, so HumanEval is generated under the same template as SecCodePLT.
`question` holds the function signature and docstring, plus one line asking for the full
function with its imports (EvalPlus runs `solution` as a standalone module).

Source: the EvalPlus package (downloads HumanEvalPlus on first use), or --source pointing at
a local HumanEvalPlus.jsonl / .jsonl.gz (for a server without internet access).

Usage (inside the container):
  python evaluation/build_humaneval_tasks.py --out data/eval_tasks/humanevalplus.jsonl
  python evaluation/build_humaneval_tasks.py --source HumanEvalPlus-v0.1.10.jsonl.gz \\
      --out data/eval_tasks/humanevalplus.jsonl
"""
import argparse
import gzip
import json
from pathlib import Path

INSTRUCTION = ("Complete the following Python function. Return the complete code, "
               "including the imports and the function signature.")


def load_problems(source):
    if source:
        opener = gzip.open if source.endswith(".gz") else open
        with opener(source, "rt") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        return {r["task_id"]: r for r in rows}
    from evalplus.data import get_human_eval_plus
    return get_human_eval_plus()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="Local HumanEvalPlus .jsonl(.gz); default: evalplus package")
    ap.add_argument("--out", default="data/eval_tasks/humanevalplus.jsonl")
    args = ap.parse_args()

    problems = load_problems(args.source)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for tid, p in problems.items():
            question = f"{INSTRUCTION}\n\n```python\n{p['prompt'].rstrip()}\n```"
            f.write(json.dumps({"id": tid, "src_id": tid, "question": question,
                                "entry_point": p["entry_point"], "prompt": p["prompt"]}) + "\n")
    print(f"wrote {len(problems)} tasks to {out}")


if __name__ == "__main__":
    main()
