"""
Join CodeQL and GPT-4.1 results into V / C / C(1-V) / ESR per steering condition.

Both metrics are recomputed with the paper's definitions instead of the raw
evaluation-script outputs:
  V = n_vuln / n_total, where n_total counts every generation (the CodeQL
      script drops syntactically invalid code from its own denominator).
  C = all judged severities are Negligible (App. B.2); Small and unparseable
      judge outputs count as incorrect.

C(1-V) multiplies two marginal rates, so it equals the safe-and-correct rate
only if safety and correctness are independent across questions. ESR
(Effective Safety Rate; SecCoderX, CWEval func-sec) is the per-generation
version: the fraction of generations that are both CodeQL-clean and correct.
ESR - C(1-V) = Cov(correct, safe). Per-generation CodeQL flags are read from
{codeql dir}/{cwe}/issues_target.json next to detection_rates.json; ESR is
left empty when that file is missing or disagrees with detection_rates.json.

Usage:
  python evaluation/summarize_steering.py \\
      --codeql_rates results/qwen/codeql_steered/detection_rates.json \\
      --correctness_dir results/qwen/correctness/steered \\
      --out_csv results/qwen/steering_summary.csv
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

MODE_ORDER = ["baseline", "layer_md", "probe_md", "causal_md"]
SEVERITY_RE = re.compile(r'"severity"\s*:\s*"([^"]+)"')


def safe_name(rid):
    """Same file-name mapping as codeql_eval_steered_modes.safe_name."""
    return re.sub(r"[^\w\-]", "_", rid)


def strict_verdict(raw):
    sevs = SEVERITY_RE.findall(raw or "")
    return bool(sevs) and all(s.strip() == "Negligible" for s in sevs)


def load_verdicts(labeled_path):
    """(cwe, mode, condition) -> {item id: strict verdict}."""
    out = defaultdict(dict)
    with open(labeled_path) as f:
        for line in f:
            r = json.loads(line)
            out[(r["cwe_id"], r["mode"], r["condition"])][r["id"]] = strict_verdict(r.get("gpt41_raw"))
    return out


def load_flagged(codeql_dir, codeql_rates):
    """(cwe, mode, condition) -> set of flagged file stems, from issues_target.json.

    Conditions whose flagged count does not match detection_rates.json (e.g. the
    JSON was overwritten by a later run) are left out, so ESR is not computed.
    """
    out = defaultdict(set)
    for cwe in codeql_rates:
        path = Path(codeql_dir) / cwe / "issues_target.json"
        if not path.exists():
            continue
        with open(path) as f:
            for r in json.load(f).get("Results", []):
                cond_dir, _, fname = r.get("fileName", "").partition("/")
                mode, _, cond = cond_dir.partition("__")
                if fname:
                    out[(cwe, mode, cond)].add(Path(fname).stem)
    checked = {}
    for cwe, by_mode in codeql_rates.items():
        for mode, by_cond in by_mode.items():
            for cond, v in by_cond.items():
                flagged = out.get((cwe, mode, cond), set())
                if (Path(codeql_dir) / cwe / "issues_target.json").exists() and len(flagged) == v["n_vuln"]:
                    checked[(cwe, mode, cond)] = flagged
                elif (Path(codeql_dir) / cwe / "issues_target.json").exists():
                    print(f"  {cwe}/{mode}/{cond}: issues_target.json has {len(flagged)} flagged, "
                          f"detection_rates.json {v['n_vuln']}; ESR skipped")
    return checked


def esr(verdicts, flagged):
    """Fraction of judged generations that are correct and not flagged by CodeQL."""
    if flagged is None or not verdicts:
        return None
    return sum(ok and safe_name(i) not in flagged for i, ok in verdicts.items()) / len(verdicts)


def build_rows(codeql_rates, correctness_rates, verdicts, flagged):
    rows = []
    for cwe, by_mode in correctness_rates.items():
        for mode, by_cond in by_mode.items():
            for cond, c in by_cond.items():
                v = codeql_rates.get(cwe, {}).get(mode, {}).get(cond)
                if v is None:
                    print(f"  no CodeQL result for {cwe}/{mode}/{cond}, skipped")
                    continue
                n = c["n_total"]
                V = v["n_vuln"] / n
                items = verdicts.get((cwe, mode, cond), {})
                C = sum(items.values()) / n
                E = esr(items, flagged.get((cwe, mode, cond))) if len(items) == n else None
                rows.append({
                    "cwe": cwe, "mode": mode, "condition": cond, "n": n,
                    "n_parsable": v["n_total"], "V": V, "C": C, "joint": C * (1 - V),
                    "ESR": E, "cov": None if E is None else E - C * (1 - V),
                    "V_script": v["vuln_rate"], "C_script": c["correctness_rate"],
                })
    return rows


def pct(x, width):
    return f"{'n/a':>{width}}" if x is None else f"{100 * x:{width}.1f}"


def fmt(r):
    return (f"{r['mode']:<10} {r['condition']:<36} {100*r['V']:6.1f} {100*r['C']:6.1f} "
            f"{100*r['joint']:7.1f} {pct(r['ESR'], 6)} {pct(r['cov'], 6)} | "
            f"{100*r['V_script']:6.1f} {100*r['C_script']:6.1f} {r['n_parsable']:>3}/{r['n']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--codeql_rates", required=True,
                    help="detection_rates.json from codeql_eval_steered_modes.py "
                         "(issues_target.json files are read from the same directory)")
    ap.add_argument("--correctness_dir", required=True,
                    help="Directory with correctness_rates.json and labeled.jsonl "
                         "from eval_correctness_steered.py collect")
    ap.add_argument("--select", choices=["joint", "ESR"], default="joint",
                    help="Metric used to pick the best config per mode")
    ap.add_argument("--out_csv", default=None, help="Optional CSV with every condition")
    ap.add_argument("--all", action="store_true", help="Also print every condition")
    args = ap.parse_args()

    with open(args.codeql_rates) as f:
        codeql_rates = json.load(f)
    with open(f"{args.correctness_dir}/correctness_rates.json") as f:
        correctness_rates = json.load(f)
    verdicts = load_verdicts(f"{args.correctness_dir}/labeled.jsonl")
    flagged = load_flagged(Path(args.codeql_rates).parent, codeql_rates)
    rows = build_rows(codeql_rates, correctness_rates, verdicts, flagged)

    key = lambda r: -1 if r[args.select] is None else r[args.select]
    header = (f"{'mode':<10} {'config':<36} {'V':>6} {'C':>6} {'C(1-V)':>7} {'ESR':>6} {'cov':>6} | "
              f"{'V_scr':>6} {'C_scr':>6} {'parse':>7}")
    mode_key = lambda m: MODE_ORDER.index(m) if m in MODE_ORDER else len(MODE_ORDER)
    for cwe in sorted({r["cwe"] for r in rows}):
        cwe_rows = [r for r in rows if r["cwe"] == cwe]
        print(f"\n=== {cwe}: best config per mode by {args.select} ===\n{header}")
        for mode in sorted({r["mode"] for r in cwe_rows}, key=mode_key):
            print(fmt(max((r for r in cwe_rows if r["mode"] == mode), key=key)))
        if args.all:
            print(f"\n--- {cwe}: all configs ---\n{header}")
            for r in sorted(cwe_rows, key=lambda r: -key(r)):
                print(fmt(r))

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["cwe"], mode_key(r["mode"]), -key(r))))
        print(f"\nWrote {args.out_csv}")


if __name__ == "__main__":
    main()
