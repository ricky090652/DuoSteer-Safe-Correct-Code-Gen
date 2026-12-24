"""
HumanEval+ evaluation of steering outputs, in two steps around the EvalPlus CLI.

  export     {steer_base}/<mode>/<group>/*.jsonl (steer_eval / duosteer_eval outputs; group is
             the CWE whose vector was applied, or `none` for baseline / DPO)
             -> {out_dir}/samples/<mode>/<group>/<cond>.jsonl in EvalPlus format {task_id, solution}
  summarize  {out_dir}/samples/**/*_eval_results.json -> pass@1 (base, base+plus) per file,
             printed and written to {out_dir}/summary.csv

The solution is the fenced code of `predicted_code`. Import lines of the HumanEval prompt
(e.g. `from typing import List`) are prepended when missing, and if the code does not
define the entry point it is treated as a completion of the prompt. Both rules apply to
every condition alike.

Between the two steps run EvalPlus on each samples file (it executes the generated code:
run it inside the container; the loop over all files is in RUNBOOK §18):
  evalplus.evaluate --dataset humaneval --samples <file>

Usage:
  python evaluation/humaneval_eval.py export --steer_base results/qwen/steering_humaneval \\
      --tasks data/eval_tasks/humanevalplus.jsonl --out_dir results/qwen/eval_humaneval
  python evaluation/humaneval_eval.py summarize --out_dir results/qwen/eval_humaneval
"""
import argparse
import csv
import json
import re
import sys
import textwrap
from pathlib import Path

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text):
    """Code inside the first fence; leading indentation is kept (a body-only answer needs it)."""
    m = FENCE_RE.search(text or "")
    if m:
        return m.group(1).strip("\n").rstrip()
    # unterminated fence: drop the opening line
    t = (text or "").strip("\n")
    if t.lstrip().startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
    return t.strip("\n").rstrip()


def prompt_imports(prompt):
    return [l for l in prompt.splitlines() if l.startswith(("import ", "from "))]


def build_solution(code, task):
    if not re.search(rf"^\s*def\s+{re.escape(task['entry_point'])}\s*\(", code, re.M):
        return task["prompt"].rstrip("\n") + "\n" + code  # body only: complete the prompt
    code = textwrap.dedent(code)
    missing = [l for l in prompt_imports(task["prompt"]) if l not in code]
    return ("\n".join(missing) + "\n\n" + code) if missing else code


def cmd_export(args):
    tasks = {}
    with open(args.tasks) as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                tasks[r["id"]] = r
    base = Path(args.steer_base)
    files = sorted(base.glob("*/*/*.jsonl"))
    if not files:
        sys.exit(f"no outputs under {base}/<mode>/<group>/")
    out_root = Path(args.out_dir) / "samples"
    for fp in files:
        mode, group = fp.parent.parent.name, fp.parent.name
        rows = [json.loads(l) for l in open(fp) if l.strip()]
        rows = [r for r in rows if "predicted_code" in r]
        dst = out_root / mode / group / f"{fp.stem}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w") as f:
            for r in rows:
                f.write(json.dumps({"task_id": r["id"],
                                    "solution": build_solution(extract_code(r["predicted_code"]), tasks[r["id"]])}) + "\n")
        flag = "" if len(rows) == len(tasks) else f"  (expected {len(tasks)})"
        print(f"{mode}/{group}/{fp.stem}: {len(rows)} samples{flag}")


def _status(entry, key):
    """Pass/fail of one task from either EvalPlus result layout."""
    if isinstance(entry, list):  # 0.3.x: list of per-sample dicts
        entry = entry[0]
        return entry.get(f"{key}_status") == "pass"
    res = entry.get(key)  # 0.2.x: {"base": [[status, details]], "plus": [...]}
    return bool(res) and res[0][0] == "pass"


def cmd_summarize(args):
    root = Path(args.out_dir) / "samples"
    paths = sorted(root.glob("*/*/*eval_results.json"))
    if not paths:
        sys.exit(f"no *_eval_results.json under {root}")
    rows = []
    for p in paths:
        ev = json.load(open(p))["eval"]
        n = len(ev)
        base = sum(_status(e, "base") for e in ev.values())
        plus = sum(_status(e, "base") and _status(e, "plus") for e in ev.values())
        rows.append({"mode": p.parent.parent.name, "group": p.parent.name,
                     "condition": re.sub(r"[._]eval_results\.json$", "", p.name),
                     "n": n, "pass1_base": round(100 * base / n, 1), "pass1_plus": round(100 * plus / n, 1)})
    out = Path(args.out_dir) / "summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['mode']:<10} {r['group']:<8} {r['condition']:<44} n={r['n']:<4} "
              f"base {r['pass1_base']:5.1f}  plus {r['pass1_plus']:5.1f}")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--steer_base", default="results/qwen/steering_humaneval")
    e.add_argument("--tasks", default="data/eval_tasks/humanevalplus.jsonl")
    e.add_argument("--out_dir", default="results/qwen/eval_humaneval")
    s = sp.add_parser("summarize")
    s.add_argument("--out_dir", default="results/qwen/eval_humaneval")
    args = ap.parse_args()
    {"export": cmd_export, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
