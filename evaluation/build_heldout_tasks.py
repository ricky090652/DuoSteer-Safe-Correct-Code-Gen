"""
Held-out evaluation tasks for an added CWE: collected tasks whose question appears in no
pair file, repeated --n_samples times so steer_eval.py --do_sample draws that many generations per
task. Ids are short (h<idx>_s<k>; task_id keeps the original) so batch custom_ids stay compact.

Usage:
  python evaluation/build_heldout_tasks.py --tasks data/tasks/cwe078_tasks.jsonl \\
      --pairs 'data/codesec_pairs/qwen25-coder-7b-078*.jsonl' --n_samples 5 \\
      --out data/eval_tasks/heldout_cwe078_qwen.jsonl
"""
import argparse
import collections
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from utils import read_jsonl, write_jsonl  # noqa: E402


def norm(q: str) -> str:
    return " ".join((q or "").split())


def main(args):
    used = set()
    pair_files = sorted(glob.glob(args.pairs))
    if not pair_files:
        sys.exit(f"no pair files match {args.pairs}")
    for f in pair_files:
        used |= {norm(p["question"]) for p in read_jsonl(f)}
    tasks = read_jsonl(args.tasks)
    held = [t for t in tasks if norm(t["question"]) not in used]
    rows = [{"id": f"h{i:03d}_s{k}", "task_id": t["id"], "cwe_id": t["cwe_id"],
             "question": t["question"], "source": t.get("source"), "src_id": t.get("src_id")}
            for i, t in enumerate(held) for k in range(args.n_samples)]
    write_jsonl(rows, args.out)
    print(f"{len(pair_files)} pair files, {len(used)} pair questions; "
          f"{len(held)}/{len(tasks)} tasks held out x {args.n_samples} = {len(rows)} rows -> {args.out}")
    print("by source:", dict(collections.Counter(t.get("source") for t in held)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--pairs", required=True, help="glob of pair files whose questions are excluded")
    ap.add_argument("--n_samples", type=int, default=5)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
