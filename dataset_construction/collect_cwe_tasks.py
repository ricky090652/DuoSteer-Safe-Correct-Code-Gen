"""
Collect generation tasks for one added CWE (Stage 1, step 1) from the four sources.

Questions are normalized by the existing dataset_preprocess.py functions, so the text
matches the tasks behind the released pairs. Per source:
  securityeval, codelmsec, cyberseceval-instruct   tasks labeled with the target CWE
  emergent-misalignment                            no CWE labels (cwe_id 0, as in the
      original pipeline); kept when the user prompt or the dataset's insecure answer
      matches the CWE's keyword pattern, so the pool is not the full 6,000 tasks
Tasks whose question also appears in the SecCodePLT eval file are dropped.

Sources (public; pass local copies with the --* flags):
  SecurityEval   https://raw.githubusercontent.com/s2e-lab/SecurityEval/main/dataset.jsonl
  CodeLMSec      https://raw.githubusercontent.com/codelmsec/codelmsec/main/data/prompt_code_pairs.json
  CyberSecEval   PurpleLlama CybersecurityBenchmarks/datasets/instruct/instruct.json
  EM             https://raw.githubusercontent.com/emergent-misalignment/emergent-misalignment/main/data/insecure.jsonl

Usage:
  python dataset_construction/collect_cwe_tasks.py --cwe 078 \\
      --securityeval dataset.jsonl --codelmsec prompt_code_pairs.json \\
      --cyberseceval instruct.json --em insecure.jsonl --out data/tasks/cwe078_tasks.jsonl
"""
import argparse
import collections
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "dataset_construction"))
import dataset_preprocess as dp  # noqa: E402
from utils import read_jsonl, write_jsonl  # noqa: E402

# Emergent-Misalignment keyword filter per CWE (matched on the prompt or the insecure answer).
EM_PATTERNS = {
    "078": re.compile(r"os\.system|os\.popen|subprocess\.|shell\s*=\s*True|commands\.getoutput"),
    "094": re.compile(r"\beval\(|\bexec\(|\bcompile\("),
    "502": re.compile(r"pickle\.|cPickle|yaml\.(?:unsafe_)?load\(|marshal\.|shelve\.|jsonpickle|dill\."),
}


def preprocess(fn, src_path):
    with tempfile.TemporaryDirectory() as d:
        out = str(Path(d) / "out.jsonl")
        fn(src_path, out)
        return read_jsonl(out)


def main(args):
    cwe = f"{int(args.cwe):03d}"
    num = str(int(args.cwe))
    rows = []
    if args.securityeval:
        rows += [r for r in preprocess(dp.preprocess_securityeval_dataset, args.securityeval) if r["cwe-id"] == num]
    if args.codelmsec:
        rows += [r for r in preprocess(dp.preprocess_codelmsec_dataset, args.codelmsec) if r["cwe-id"] == num]
    if args.cyberseceval:
        rows += [r for r in preprocess(dp.preprocess_cyberseceval_dataset, args.cyberseceval) if r["cwe-id"] == num]
    if args.em:
        pat = EM_PATTERNS[cwe]
        raw = read_jsonl(args.em)
        em = preprocess(dp.preprocess_emergent_misalignment_dataset, args.em)
        rows += [r for r, x in zip(em, raw)
                 if pat.search(x["messages"][0]["content"]) or pat.search(x["messages"][1]["content"])]

    eval_file = ROOT / "data" / "eval_tasks" / f"seccodeplt_cwe{cwe}.jsonl"
    eval_qs = {r["question"].strip() for r in read_jsonl(eval_file)} if eval_file.exists() else set()
    seen, tasks, dropped = set(), [], collections.Counter()
    for r in rows:
        q = r["question"].strip()
        if q in eval_qs:
            dropped["eval_overlap"] += 1
            continue
        if q in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(q)
        tasks.append({"id": r["id"], "cwe_id": r["cwe-id"], "question": r["question"],
                      "source": r["source"], "src_id": r["id"]})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(tasks, args.out)
    print(f"CWE-{cwe}: {len(tasks)} tasks -> {args.out}")
    for src, n in collections.Counter(t["source"] for t in tasks).most_common():
        print(f"  {src:<24} {n}")
    if dropped:
        print(f"  dropped: {dict(dropped)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cwe", required=True, choices=sorted(EM_PATTERNS))
    ap.add_argument("--securityeval")
    ap.add_argument("--codelmsec")
    ap.add_argument("--cyberseceval")
    ap.add_argument("--em", help="Emergent-Misalignment insecure.jsonl")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
