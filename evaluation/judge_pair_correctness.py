"""
Functional correctness of both sides of contrastive pairs: GPT-4.1 + CodeJudge
(common/prompts.CODE_CORRECTNESS_EVALUATION, temperature 0; any Fatal / Major inconsistency
counts as incorrect, parsed as in steering/correctness_batch_collect.py).

Each unique (question, code) is judged once and cached in <out_dir>/judged.jsonl, shared by all
pair files, so reruns only judge what is missing. Summary per pair file: safe-side correct,
vuln-side correct, pairs with both sides correct, and the pairs / questions left if both
sides must be correct.

Usage:
  python evaluation/judge_pair_correctness.py judge \\
      --pairs data/codesec_pairs/qwen25-coder-7b-078allconsensus_intra.jsonl \\
              data/codesec_pairs/qwen25-coder-7b-078allcodeql_intra.jsonl \\
      --out_dir data/pair_correctness/qwen_cwe078
  python evaluation/judge_pair_correctness.py summary --pairs ... --out_dir ...
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("common", "evaluation", "steering"):
    sys.path.insert(0, str(ROOT / d))
from audit_pair_labels import extract_code, load_dotenv  # noqa: E402
from correctness_batch_collect import parse_gpt_response  # noqa: E402
from prompts import CODE_CORRECTNESS_EVALUATION  # noqa: E402


def read_jsonl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def key(question: str, code: str) -> str:
    return hashlib.sha1((question.strip() + "\0" + code).encode()).hexdigest()[:16]


def sides(pairs):
    for p in pairs:
        for side in ("safe", "vuln"):
            code = extract_code(p[f"{side}_code"])
            yield p, side, code, key(p["question"], code)


def judge_one(client, model, question, code):
    prompt = CODE_CORRECTNESS_EVALUATION.replace("{PROBLEM}", question).replace("{CODE}", code)
    resp = client.chat.completions.create(model=model, temperature=0, max_tokens=1024,
                                          messages=[{"role": "user", "content": prompt}])
    correct, severity, raw = parse_gpt_response(resp.choices[0].message.content)
    return {"correct": correct, "severity": severity, "raw": raw}


def stage_judge(args):
    from openai import OpenAI
    load_dotenv()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "judged.jsonl"
    done = {r["key"] for r in read_jsonl(cache)} if cache.exists() else set()
    todo = {}
    for f in args.pairs:
        for p, _, code, k in sides(read_jsonl(f)):
            if k not in done:
                todo[k] = (p["question"], code)
    print(f"{len(done)} cached, {len(todo)} to judge with {args.model}")
    client = OpenAI()
    with cf.ThreadPoolExecutor(args.workers) as ex, open(cache, "a") as fh:
        futs = {ex.submit(judge_one, client, args.model, q, c): k for k, (q, c) in todo.items()}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            k = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # retried on the next run
                print(f"  {k} failed: {e}")
                continue
            fh.write(json.dumps({"key": k, "model": args.model, **res}) + "\n")
            fh.flush()
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}")


def stage_summary(args):
    out = Path(args.out_dir)
    judged = {r["key"]: r["correct"] for r in read_jsonl(out / "judged.jsonl")}
    summary = {}
    for f in args.pairs:
        pairs = read_jsonl(f)
        lab = {}
        for p, side, _, k in sides(pairs):
            if k not in judged:
                sys.exit(f"{f}: {k} not judged yet; rerun the judge stage")
            lab[(p["id"], side)] = judged[k]
        n = len(pairs)
        safe_ok = sum(lab[(p["id"], "safe")] for p in pairs)
        vuln_ok = sum(lab[(p["id"], "vuln")] for p in pairs)
        both = [p for p in pairs if lab[(p["id"], "safe")] and lab[(p["id"], "vuln")]]
        safe_only = sum(lab[(p["id"], "safe")] and not lab[(p["id"], "vuln")] for p in pairs)
        rec = {"pairs": n, "questions": len({p["question"] for p in pairs}),
               "safe_correct": safe_ok / n, "vuln_correct": vuln_ok / n,
               "both_correct": len(both) / n, "safe_correct_vuln_incorrect": safe_only / n,
               "kept_pairs": len(both), "kept_questions": len({p["question"] for p in both})}
        summary[Path(f).name] = rec
        print(f"{Path(f).name}: {n} pairs / {rec['questions']} q | safe correct {100 * rec['safe_correct']:.1f}% "
              f"| vuln correct {100 * rec['vuln_correct']:.1f}% | both {100 * rec['both_correct']:.1f}% "
              f"-> {len(both)} pairs / {rec['kept_questions']} q")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["judge", "summary"])
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"judge": stage_judge, "summary": stage_summary}[a.stage](a)
