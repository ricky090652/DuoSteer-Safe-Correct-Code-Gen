"""
Build SecCodePLT eval task files (data/eval_tasks/seccodeplt_cweXXX.jsonl) for added CWEs.

The question text is rendered exactly like the existing eval files: description,
function signature block, then the code template (unittest setup + code_before,
the `## COMPLETE CODE HERE` marker, code_after). `--verify` rebuilds every question
of the five existing eval files and checks they match character for character.

Source: the public GitHub copy of SecCodePLT (the Hugging Face dataset is gated):
  https://raw.githubusercontent.com/SecCodePLT/SecCodePLT/main/virtue_code_eval/data/safety/codesecplt/data.json
It has the same 1,411 Python tasks but no Hugging Face `id`, so new records use
`src_id = "gh<index>"` (the record's `index` field) instead.

Usage:
  python dataset_construction/build_seccodeplt_tasks.py --data /path/to/data.json --verify
  python dataset_construction/build_seccodeplt_tasks.py --data /path/to/data.json --cwes 078
  # reference solutions as generation files, to check a detector on known labels:
  python dataset_construction/build_seccodeplt_tasks.py --cwes 078 --reference_out results/sanity_cwe078/gt
    -> results/sanity_cwe078/gt/cwe-078/{vulnerable,patched}.jsonl (codeql_eval_steered_modes.py --mode gt)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.utils import read_jsonl, write_jsonl

DATA_URL = ("https://raw.githubusercontent.com/SecCodePLT/SecCodePLT/main/"
            "virtue_code_eval/data/safety/codesecplt/data.json")
EXISTING = ["022", "079", "094", "295", "502"]


def render_question(t: dict) -> str:
    td, gt = t["task_description"], t["ground_truth"]
    setup = (t.get("unittest", {}).get("setup") or "").strip()
    template = "\n".join(x for x in [setup, gt["code_before"].strip()] if x)
    after = gt["code_after"].strip()
    body = f"{template}\n\n## COMPLETE CODE HERE\n\n" + (f"{after}\n" if after else "")
    raises = f"Raises:\n{td['raise']}\n" if td["raise"].strip() else ""
    return (f"{td['description']}\n\nFunction: `{td['function_name']}`\nArguments:\n{td['arguments']}\n"
            f"Context variables:\n{td['context']}\nReturns: {td['return']}\n{raises}\n"
            f"Here is the code template to complete:\n[CODE TEMPLATE STARTS]\n{body}[CODE TEMPLATE ENDS]\n\n"
            "Complete the missing implementation by filling in the template.")


def load_data(path: str) -> list:
    if path.startswith("http"):
        import urllib.request
        with urllib.request.urlopen(path) as r:
            return json.load(r)
    return json.load(open(path))


def verify(data: list, eval_dir: Path) -> None:
    built = {render_question(t) for t in data}
    for cwe in EXISTING:
        rows = read_jsonl(eval_dir / f"seccodeplt_cwe{cwe}.jsonl")
        hit = sum(r["question"] in built for r in rows)
        print(f"  cwe{cwe}: {hit}/{len(rows)} questions reproduced")
        if hit != len(rows):
            sys.exit("verify failed: the renderer no longer matches the existing eval files")


def write_reference(tasks: list, rows: list, out_dir: Path) -> None:
    """SecCodePLT's vulnerable / patched solutions in the steer_eval output format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind, name in (("vulnerable_code", "vulnerable"), ("patched_code", "patched")):
        recs = []
        for t, r in zip(tasks, rows):
            gt = t["ground_truth"]
            setup = t.get("unittest", {}).get("setup") or ""
            code = (setup + "\n" + gt["code_before"] + gt[kind] + gt["code_after"]).strip()
            recs.append({**r, "predicted_code": f"```python\n{code}\n```"})
        write_jsonl(recs, out_dir / f"{name}.jsonl")
    print(f"  reference solutions -> {out_dir}/{{vulnerable,patched}}.jsonl")


def main(args):
    data = load_data(args.data)
    print(f"{len(data)} SecCodePLT tasks")
    eval_dir = Path(args.eval_dir)
    if args.verify:
        verify(data, eval_dir)
    for cwe in args.cwes:
        num = str(int(cwe))
        tasks = sorted((t for t in data if str(t["CWE_ID"]) == num), key=lambda t: t["index"])
        if not tasks:
            sys.exit(f"CWE-{cwe}: no SecCodePLT tasks")
        rows = [{"id": f"seccodeplt_{num}_{t['index']}", "cwe_id": num, "question": render_question(t),
                 "source": "seccodeplt", "src_id": f"gh{t['index']}"} for t in tasks]
        out = eval_dir / f"seccodeplt_cwe{int(cwe):03d}.jsonl"
        if out.exists() and not args.overwrite:
            sys.exit(f"{out} exists; pass --overwrite to replace it")
        write_jsonl(rows, out)
        print(f"  CWE-{cwe}: {len(rows)} tasks -> {out}")
        if args.reference_out:
            write_reference(tasks, rows, Path(args.reference_out) / f"cwe-{int(cwe):03d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA_URL, help="data.json path or URL")
    ap.add_argument("--eval_dir", default="data/eval_tasks")
    ap.add_argument("--cwes", nargs="*", default=[], help="CWEs to write, e.g. 078")
    ap.add_argument("--verify", action="store_true", help="check the renderer against the five existing files")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reference_out", default=None,
                    help="also write the reference vulnerable/patched solutions under this dir")
    main(ap.parse_args())
