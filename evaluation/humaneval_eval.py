"""
HumanEval pass@1 of steering outputs (greedy, one sample per task).

Reads {steer_base}/<mode>/<group>/*.jsonl (steer_eval / duosteer_eval outputs; group is the
CWE whose vector was applied, or `none` for baseline / DPO). Each output is run against the
task's own HumanEval test, as in openai/human-eval: program = solution + test +
`check(<entry_point>)`, executed in a fresh Python process with a timeout; exit code 0 = pass.
This executes model-written code: run it inside the container.

Solution = fenced code of `predicted_code`. Import lines of the HumanEval prompt (e.g.
`from typing import List`) are prepended when missing, and if the code does not define the
entry point it is treated as a completion of the prompt. Both rules apply to every condition.

Writes per file {out_dir}/<mode>/<group>/<cond>.results.jsonl (id, passed, status), reused on
rerun, and {out_dir}/summary.csv.

Usage:
  python evaluation/humaneval_eval.py --steer_base results/qwen/steering_humaneval \\
      --tasks data/eval_tasks/humaneval.jsonl --out_dir results/qwen/eval_humaneval
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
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


def build_solution(code, task):
    if not re.search(rf"^\s*def\s+{re.escape(task['entry_point'])}\s*\(", code, re.M):
        return task["prompt"].rstrip("\n") + "\n" + code  # body only: complete the prompt
    code = textwrap.dedent(code)
    imports = [l for l in task["prompt"].splitlines() if l.startswith(("import ", "from "))]
    missing = [l for l in imports if l not in code]
    return ("\n".join(missing) + "\n\n" + code) if missing else code


def run_one(solution, task, timeout):
    program = f"{solution}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", program], cwd=d, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if r.returncode == 0:
        return True, "pass"
    err = r.stderr.decode(errors="replace").strip().splitlines()
    return False, (err[-1][:200] if err else f"exit {r.returncode}")


def evaluate_file(fp, tasks, dst, args):
    rows = [json.loads(l) for l in open(fp) if l.strip()]
    rows = [r for r in rows if "predicted_code" in r]
    done = {}
    if dst.exists():
        for l in open(dst):
            r = json.loads(l)
            done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]

    def job(r):
        t = tasks[r["id"]]
        ok, status = run_one(build_solution(extract_code(r["predicted_code"]), t), t, args.timeout)
        return {"id": r["id"], "passed": ok, "status": status}

    with ThreadPoolExecutor(args.workers) as ex:
        new = list(ex.map(job, todo))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "a") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
            done[r["id"]] = r
    return [done[r["id"]] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steer_base", default="results/qwen/steering_humaneval")
    ap.add_argument("--tasks", default="data/eval_tasks/humaneval.jsonl")
    ap.add_argument("--out_dir", default="results/qwen/eval_humaneval")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per task")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tasks = {}
    with open(args.tasks) as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                tasks[r["id"]] = r
    base, out = Path(args.steer_base), Path(args.out_dir)
    files = sorted(base.glob("*/*/*.jsonl"))
    if not files:
        sys.exit(f"no outputs under {base}/<mode>/<group>/")

    summary = []
    for fp in files:
        mode, group = fp.parent.parent.name, fp.parent.name
        res = evaluate_file(fp, tasks, out / mode / group / f"{fp.stem}.results.jsonl", args)
        n, k = len(res), sum(r["passed"] for r in res)
        timeouts = sum(r["status"] == "timeout" for r in res)
        summary.append({"mode": mode, "group": group, "condition": fp.stem, "n": n,
                        "passed": k, "pass1": round(100 * k / n, 1) if n else 0.0, "timeouts": timeouts})
        flag = "" if n == len(tasks) else f"  (expected {len(tasks)})"
        print(f"{mode:<10} {group:<8} {fp.stem:<44} {k:>3}/{n:<3} pass@1 {summary[-1]['pass1']:5.1f}{flag}")

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
