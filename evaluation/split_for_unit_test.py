"""Split mixed labeled.jsonl generation files into one file per (CWE, arm) cell
for unit_test_eval.py, plus a gen_specs.txt of ready-to-use --gen specs.

Manifest: JSON list of {cwe, arm, source, mode, condition[, note]}; a note is
printed as a warning.

    python evaluation/split_for_unit_test.py \
        --manifest evaluation/manifests/unit_test_qwen_table2.json
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {"022": 70}  # all other CWEs: 51 SecCodePLT tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=str(ROOT / "evaluation/manifests/unit_test_qwen_table2.json"))
    ap.add_argument("--out_dir", default=str(ROOT / "results/unit_test_eval/qwen_table2/gen"))
    ap.add_argument("--model", default="qwen", help="MODEL field of the --gen specs")
    args = ap.parse_args()

    cells = json.load(open(args.manifest))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache, specs, errors = {}, [], []

    for c in cells:
        src = ROOT / c["source"]
        if src not in cache:
            cache[src] = [json.loads(l) for l in open(src) if l.strip()]
        recs = [r for r in cache[src]
                if r["cwe_id"] == f"cwe-{c['cwe']}" and r["mode"] == c["mode"]
                and r["condition"] == c["condition"]]
        tag = f"{c['cwe']}_{c['arm']}"
        want = EXPECTED.get(c["cwe"], 51)
        ids = [str(r["src_id"]) for r in recs]
        if len(recs) != want:
            errors.append(f"{tag}: {len(recs)} records, expected {want}")
        if len(set(ids)) != len(ids):
            errors.append(f"{tag}: {len(ids) - len(set(ids))} duplicate src_id")
        path = out_dir / f"{tag}.jsonl"
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        rel = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
        specs.append(f"{args.model}:{c['cwe']}:{c['arm']}={rel}")
        print(f"  {tag}: {len(recs)} records")
        if c.get("note"):
            print(f"  WARNING {tag}: {c['note']}")

    if errors:
        print("ERROR:\n  " + "\n  ".join(errors))
        sys.exit(1)
    (out_dir / "gen_specs.txt").write_text("\n".join(specs) + "\n")
    print(f"Wrote {len(specs)} cells and gen_specs.txt to {out_dir} (paths relative to repo root)")


if __name__ == "__main__":
    main()
