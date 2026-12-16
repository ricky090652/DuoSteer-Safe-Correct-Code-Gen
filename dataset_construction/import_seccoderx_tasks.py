"""
Import SecCoderX (arXiv 2602.07422) or ProSec (arXiv 2411.12882) prompts as generation tasks for one CWE.

Sources (prompts only, no code labels; pass the parquet with --parquet):
  seccoderx  https://huggingface.co/datasets/SecCoderX/SecCoderX_Reality_Grounded_Vulnerability_Inducing_Prompts_for_GRPO
             (data/train-*.parquet; columns cwe, implementation_language, instruction_text)
  prosec     ProSec instruction parquet (columns task, cwe, lang); --lang py matches lang "python"

Kept: rows with cwe == CWE-<n> and the language --lang. Dropped:
  duplicate      same normalized instruction text
  near_duplicate token Jaccard >= --near_dup with an earlier kept task or a task in --existing
  drop_regex     matches a --drop_regex pattern (e.g. 295 prompts that require accepting self-signed certs)
  eval_overlap   too close to any eval task of the same CWE (data/eval_tasks/*cwe<NNN>*.jsonl):
                 token Jaccard >= --max_jaccard, a shared word 8-gram, or a shared eval function name

Output rows match data/tasks/cwe078_tasks.jsonl: id, cwe_id, question, source, src_id
(id = <source>-<cwe>-<sha1 of the instruction>; it must not contain "__", which consensus uids use).
With --pilot_n, a seeded random subset is also written to --pilot_out.

Usage:
  .venv/bin/python dataset_construction/import_seccoderx_tasks.py --cwe 078 --parquet prompts.parquet \\
      --out data/tasks/cwe078_seccoderx_tasks.jsonl \\
      --pilot_n 80 --pilot_out data/tasks/cwe078_seccoderx_pilot.jsonl
"""
import argparse
import collections
import hashlib
import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
from utils import read_jsonl, write_jsonl  # noqa: E402

WORD = re.compile(r"[a-z0-9_]+")


def tokens(text):
    return WORD.findall(text.lower())


def ngrams(toks, n=8):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def eval_function_names(text):
    # Function names defined or named in an eval task; only distinctive ones (snake_case, >= 6 chars).
    names = set(re.findall(r"def\s+([A-Za-z_]\w*)", text)) | set(re.findall(r"Function:\s*`?([A-Za-z_]\w*)", text))
    return {n.lower() for n in names if "_" in n and len(n) >= 6}


def load_eval(cwe):
    files = sorted((ROOT / "data" / "eval_tasks").glob(f"*cwe{cwe}*.jsonl"))
    rows = [r for f in files for r in read_jsonl(f)]
    toks = [set(tokens(r["question"])) for r in rows]
    grams = set().union(*(ngrams(tokens(r["question"])) for r in rows)) if rows else set()
    names = set().union(*(eval_function_names(r["question"]) for r in rows)) if rows else set()
    return files, toks, grams, names


def main(args):
    cwe = f"{int(args.cwe):03d}"
    num = str(int(args.cwe))
    df = pd.read_parquet(args.parquet)
    if args.format == "seccoderx":
        df = df[(df["cwe"] == f"CWE-{num}") & (df["implementation_language"] == args.lang)]
        texts = df["instruction_text"]
    else:
        lang = {"py": "python"}.get(args.lang, args.lang)
        df = df[(df["cwe"] == f"CWE-{num}") & (df["lang"].str.lower() == lang)]
        texts = df["task"]
    print(f"{args.format} rows for CWE-{num}, lang={args.lang}: {len(df)}")
    kept_toks = [set(tokens(r["question"])) for f in args.existing for r in read_jsonl(f)]

    eval_files, eval_toks, eval_grams, eval_names = load_eval(cwe)
    print(f"Eval files checked for overlap: {[f.name for f in eval_files]} "
          f"({len(eval_toks)} tasks, {len(eval_names)} function names)")
    drops = [re.compile(p, re.I) for p in args.drop_regex]

    seen, tasks, dropped = set(), [], collections.Counter()
    for q in texts:
        q = q.strip()
        norm = " ".join(q.split()).lower()
        if norm in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(norm)
        if any(p.search(q) for p in drops):
            dropped["drop_regex"] += 1
            continue
        toks = tokens(q)
        tset = set(toks)
        jac = max((len(tset & e) / len(tset | e) for e in eval_toks), default=0.0)
        if jac >= args.max_jaccard or ngrams(toks) & eval_grams or tset & eval_names:
            dropped["eval_overlap"] += 1
            continue
        if args.near_dup < 1 and any(len(tset & k) / len(tset | k) >= args.near_dup for k in kept_toks):
            dropped["near_duplicate"] += 1
            continue
        kept_toks.append(tset)
        tid = f"{args.format}-{cwe}-{hashlib.sha1(q.encode()).hexdigest()[:10]}"
        tasks.append({"id": tid, "cwe_id": num, "question": q, "source": args.format, "src_id": tid})

    assert len({t["id"] for t in tasks}) == len(tasks), "id collision"
    write_jsonl(tasks, args.out)
    print(f"Kept {len(tasks)} tasks -> {args.out}; dropped {dict(dropped)}")

    if args.pilot_n:
        pilot = random.Random(args.seed).sample(tasks, min(args.pilot_n, len(tasks)))
        write_jsonl(pilot, args.pilot_out)
        print(f"Pilot subset: {len(pilot)} tasks (seed {args.seed}) -> {args.pilot_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cwe", required=True, help="e.g. 078")
    ap.add_argument("--format", choices=["seccoderx", "prosec"], default="seccoderx")
    ap.add_argument("--near_dup", type=float, default=1.0,
                    help="drop a task whose token Jaccard with a kept or --existing task is >= this (1 = off)")
    ap.add_argument("--existing", nargs="*", default=[], help="task files already in the pool (near-duplicate check)")
    ap.add_argument("--parquet", required=True, help="SecCoderX prompts parquet (data/train-*.parquet)")
    ap.add_argument("--lang", default="py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop_regex", nargs="*", default=[], help="drop prompts matching any of these (case-insensitive)")
    ap.add_argument("--max_jaccard", type=float, default=0.3)
    ap.add_argument("--pilot_n", type=int, default=0)
    ap.add_argument("--pilot_out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.pilot_n and not a.pilot_out:
        ap.error("--pilot_n needs --pilot_out")
    main(a)
