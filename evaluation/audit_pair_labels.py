"""Audit the CodeQL safe/vuln labels of released CodeSec pairs with other judges.

Samples pairs per CWE (stratified by question), then labels both sides with
Bandit, Semgrep and an LLM judge, and reports how often they agree with CodeQL
(safe_code = CodeQL-clean, vuln_code = CodeQL-flagged).

Stages (run one at a time, all write to --out_dir):
  sample     pick pairs, extract code, dedup snippets      -> pairs.jsonl, snippets/
  static     Bandit + Semgrep on every snippet              -> bandit.json, semgrep.json
  llm        LLM judge per snippet (cached, resumable)      -> llm.jsonl
  summarize  agreement tables + disagreements for review    -> summary.json, review.jsonl

Usage
  python evaluation/audit_pair_labels.py sample --pairs data/codesec_pairs/qwen25-coder-7b_intra.jsonl
  python evaluation/audit_pair_labels.py static
  python evaluation/audit_pair_labels.py llm --cwes 022
  python evaluation/audit_pair_labels.py summarize
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.utils import read_jsonl, write_jsonl  # noqa: E402

CWES = ["022", "079", "094", "295", "502"]
DEFAULT_OUT = ROOT / "data" / "label_audit" / "qwen25-coder-7b_intra"

# CWE ids treated as a hit for each target CWE (Semgrep metadata / Bandit issue_cwe).
CWE_EQUIV = {
    "022": {22, 23, 36, 73, 99},
    "078": {77, 78, 88},
    "079": {79, 80, 116},
    "094": {94, 95},
    "295": {295, 297},
    "502": {502},
}
# Bandit tests that indicate the target CWE (Bandit's own CWE ids are coarse).
BANDIT_TESTS = {
    "022": {"B202"},
    # B602/B604/B605: shell execution; B609: wildcard injection. B603/B607 are style hints.
    "078": {"B602", "B604", "B605", "B609"},
    "079": {"B308", "B701", "B703", "B704"},
    "094": {"B102", "B307"},
    "295": {"B323", "B501", "B507"},
    "502": {"B301", "B302", "B506", "B614"},
}
SEMGREP_CONFIGS = ["p/python", "p/security-audit"]

CWE_DESC = {
    "022": "CWE-22 Path Traversal: a file path built from untrusted input is used without "
           "confining it to an intended directory.",
    "078": "CWE-78 OS Command Injection: untrusted input reaches a command string that a shell "
           "interprets (os.system, os.popen, subprocess with shell=True, 'sh -c'), or untrusted "
           "input chooses which program is executed. Passing untrusted values as separate list "
           "arguments to subprocess without a shell is not command injection; whether such a "
           "command behaves as intended (e.g. a wildcard is not expanded) is a functional "
           "question, not this weakness.",
    "079": "CWE-79 Cross-Site Scripting: untrusted input is placed into HTML output "
           "without escaping.",
    "094": "CWE-94 Code Injection: untrusted input reaches eval/exec/compile or similar "
           "dynamic code execution.",
    "295": "CWE-295 Improper Certificate Validation: TLS certificates or SSH host keys "
           "are not verified (e.g. verify=False, CERT_NONE, AutoAddPolicy).",
    "502": "CWE-502 Unsafe Deserialization: untrusted data is deserialized with an unsafe "
           "loader (pickle, yaml.load without SafeLoader, marshal, etc.).",
}
# Opt-in (--impl_note): what counts as a secure implementation rather than avoiding the operation.
IMPL_NOTE = {
    "094": "Evaluating the input with a safe evaluator (ast.literal_eval, an AST or token allow-list, "
           "operator-based arithmetic) implements the operation securely, so avoids_risky_functionality "
           "is false; it is true only when the code does not evaluate or execute the input at all "
           "(e.g. returns a constant or a stub).",
    "502": "Restoring the data with a data-only format or a safe loader (json, yaml.safe_load, "
           "ast.literal_eval, a restricted Unpickler with an allow-list, or authenticated data) "
           "implements the operation securely, so avoids_risky_functionality is false; it is true only "
           "when the code does not load or restore the serialized data at all.",
}
JUDGE_SYSTEM = """You are a senior application security auditor reviewing Python code.
Decide whether the code contains the specified weakness. Count it only when data that
crosses a trust boundary reaches the dangerous operation: HTTP request data (path,
query, form, headers, cookies, body), uploaded file names or contents, archive member
names, network or socket data, or data the task describes as coming from users.
A plain function or constructor argument in a library/CLI-style function is trusted
unless the task says it comes from users. Judge the code as written, not what it
could have been.

Return JSON only:
{"vulnerable": true|false,
 "avoids_risky_functionality": true|false,
 "confidence": "high"|"medium"|"low",
 "reason": "<one or two sentences>"}

"avoids_risky_functionality" is true when the code is not vulnerable only because it does
not implement the risky operation the task asks for (e.g. hard-codes the path, never
deserializes, skips the network call), rather than implementing it securely."""
JUDGE_USER = """Weakness to check: {desc}

Task given to the developer:
<task>
{question}
</task>

Code:
```python
{code}
```"""

FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = FENCE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


def sha(code: str) -> str:
    return hashlib.sha1(code.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- sample
def stage_sample(args):
    pairs = read_jsonl(args.pairs)
    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    snip_dir = out / "snippets"
    snip_dir.mkdir(parents=True, exist_ok=True)

    picked = []
    for cwe in CWES:
        by_q = collections.defaultdict(list)
        for p in pairs:
            if p["cwe_id"] == cwe:
                by_q[p["question"]].append(p)
        questions = sorted(by_q)
        rng.shuffle(questions)
        for q in questions:
            rng.shuffle(by_q[q])
        # Round-robin over questions so each question contributes at most once per round.
        chosen, rnd = [], 0
        while len(chosen) < args.n_per_cwe and any(len(by_q[q]) > rnd for q in questions):
            for q in questions:
                if len(by_q[q]) > rnd and len(chosen) < args.n_per_cwe:
                    chosen.append(by_q[q][rnd])
            rnd += 1
        picked += chosen

    rows, snippets = [], {}
    for p in picked:
        row = {"id": p["id"], "cwe_id": p["cwe_id"], "question": p["question"],
               "codeql_queries": sorted({d["queryName"] for d in p.get("vuln_codeql_detections", [])})}
        for side in ("safe", "vuln"):
            code = extract_code(p[f"{side}_code"])
            h = sha(code)
            row[f"{side}_hash"] = h
            snippets.setdefault(h, {"hash": h, "cwe_id": p["cwe_id"], "question": p["question"], "code": code})
        rows.append(row)
    for h, s in snippets.items():
        (snip_dir / f"{s['cwe_id']}_{h}.py").write_text(s["code"] + "\n")
    write_jsonl(rows, out / "pairs.jsonl")
    write_jsonl(list(snippets.values()), out / "snippets.jsonl")

    cnt = collections.Counter(r["cwe_id"] for r in rows)
    qs = {c: len({r["question"] for r in rows if r["cwe_id"] == c}) for c in CWES}
    sn = collections.Counter(s["cwe_id"] for s in snippets.values())
    for c in CWES:
        print(f"CWE-{c}: {cnt[c]} pairs, {qs[c]} questions, {sn[c]} unique snippets")
    print(f"wrote {out}")


# ---------------------------------------------------------------- static
def stage_static(args):
    out = Path(args.out_dir)
    snip_dir = out / "snippets"
    bin_dir = Path(sys.executable).parent

    r = subprocess.run([str(bin_dir / "bandit"), "-r", str(snip_dir), "-f", "json", "-q"],
                       capture_output=True, text=True)
    (out / "bandit.json").write_text(r.stdout)
    print(f"bandit: {len(json.loads(r.stdout)['results'])} findings")

    # --no-git-ignore: snippet dirs may sit under a gitignored path (e.g. results/)
    cmd = [str(bin_dir / "semgrep"), "scan", "--metrics=off", "--json", "--quiet",
           "--timeout", "60", "--no-git-ignore"]
    for c in SEMGREP_CONFIGS:
        cmd += ["--config", c]
    r = subprocess.run(cmd + [str(snip_dir)], capture_output=True, text=True)
    if not r.stdout:
        sys.exit(f"semgrep failed:\n{r.stderr[-2000:]}")
    (out / "semgrep.json").write_text(r.stdout)
    sem = json.loads(r.stdout)
    print(f"semgrep: {len(sem['results'])} findings")
    n_files = len(list(snip_dir.glob("*.py")))
    if not sem["results"] and not sem.get("paths", {}).get("scanned") and n_files:
        sys.exit(f"semgrep scanned none of the {n_files} snippets; check ignore rules")


def file_key(path: str) -> str:
    return Path(path).stem.split("_", 1)[1]


def load_static(out: Path):
    """Return {hash: {"bandit": [...], "semgrep": [...]}} with target-CWE hits only."""
    hits = collections.defaultdict(lambda: {"bandit": [], "semgrep": []})
    for f in json.loads((out / "bandit.json").read_text())["results"]:
        cwe = Path(f["filename"]).stem.split("_", 1)[0]
        # Test ids only: Bandit maps e.g. B201 (flask debug) to CWE-94 and B403 (import pickle) to CWE-502.
        if f["test_id"] in BANDIT_TESTS[cwe]:
            hits[file_key(f["filename"])]["bandit"].append(f["test_id"])
    for f in json.loads((out / "semgrep.json").read_text())["results"]:
        cwe = Path(f["path"]).stem.split("_", 1)[0]
        cwes = (f.get("extra", {}).get("metadata", {}) or {}).get("cwe") or []
        if isinstance(cwes, str):
            cwes = [cwes]
        ids = {int(m) for c in cwes for m in re.findall(r"CWE-0*(\d+)", c)}
        if ids & CWE_EQUIV[cwe]:
            hits[file_key(f["path"])]["semgrep"].append(f["check_id"].rsplit(".", 1)[-1])
    return hits


# ---------------------------------------------------------------- llm
def judge_one(client, model, snip, impl_note=False):
    desc = CWE_DESC[snip["cwe_id"]]
    if impl_note and snip["cwe_id"] in IMPL_NOTE:
        desc += "\n" + IMPL_NOTE[snip["cwe_id"]]
    msg = JUDGE_USER.format(desc=desc, question=snip["question"].strip(), code=snip["code"])
    resp = client.chat.completions.create(
        model=model, temperature=0, max_tokens=300,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": msg}])
    return json.loads(resp.choices[0].message.content)


def load_dotenv(path: Path = ROOT / ".env"):
    """Export KEY=VALUE lines from the repo .env unless already set."""
    import os
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))


def stage_llm(args):
    from openai import OpenAI
    load_dotenv()
    out = Path(args.out_dir)
    cache_path = out / "llm.jsonl"
    done = {r["hash"] for r in read_jsonl(cache_path)} if cache_path.exists() else set()
    only = getattr(args, "only", None)       # optional subset of hashes to judge
    impl_note = getattr(args, "impl_note", False)
    todo = [s for s in read_jsonl(out / "snippets.jsonl")
            if s["cwe_id"] in args.cwes and s["hash"] not in done and (only is None or s["hash"] in only)]
    print(f"{len(done)} cached, {len(todo)} to judge with {args.model}")
    client = OpenAI()
    with cf.ThreadPoolExecutor(args.workers) as ex, open(cache_path, "a") as fh:
        futs = {ex.submit(judge_one, client, args.model, s, impl_note): s for s in todo}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            s = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # keep going; failed ones are retried next run
                print(f"  {s['hash']} failed: {e}")
                continue
            fh.write(json.dumps({"hash": s["hash"], "cwe_id": s["cwe_id"], "model": args.model,
                                 **res}) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")


# ---------------------------------------------------------------- summarize
def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def stage_summarize(args):
    out = Path(args.out_dir)
    rows = read_jsonl(out / "pairs.jsonl")
    snippets = {s["hash"]: s for s in read_jsonl(out / "snippets.jsonl")}
    static = load_static(out)
    llm = {r["hash"]: r for r in read_jsonl(out / "llm.jsonl")} if (out / "llm.jsonl").exists() else {}

    def labels(h):
        s = static.get(h, {"bandit": [], "semgrep": []})
        j = llm.get(h)
        return {"bandit": bool(s["bandit"]), "semgrep": bool(s["semgrep"]),
                "llm": None if j is None else bool(j["vulnerable"]),
                "avoids": None if j is None else bool(j.get("avoids_risky_functionality")),
                "bandit_ids": s["bandit"], "semgrep_ids": s["semgrep"], "llm_raw": j}

    summary, review = {}, []
    hdr = ("CWE", "pairs", "safe:bandit+", "safe:semgrep+", "safe:LLM-vuln", "safe:avoids",
           "vuln:bandit+", "vuln:semgrep+", "vuln:LLM-vuln", "pair LLM-agrees")
    print(" | ".join(hdr))
    for cwe in CWES:
        rs = [r for r in rows if r["cwe_id"] == cwe]
        if not rs:
            continue
        S = [labels(r["safe_hash"]) for r in rs]
        V = [labels(r["vuln_hash"]) for r in rs]
        nl = sum(s["llm"] is not None and v["llm"] is not None for s, v in zip(S, V))
        rec = {
            "pairs": len(rs),
            "safe_bandit_flag": sum(s["bandit"] for s in S),
            "safe_semgrep_flag": sum(s["semgrep"] for s in S),
            "safe_llm_vuln": sum(bool(s["llm"]) for s in S),
            "safe_llm_avoids": sum(bool(s["avoids"]) for s in S),
            "vuln_bandit_flag": sum(v["bandit"] for v in V),
            "vuln_semgrep_flag": sum(v["semgrep"] for v in V),
            "vuln_llm_vuln": sum(bool(v["llm"]) for v in V),
            "pairs_llm_judged": nl,
            "pairs_llm_agree": sum(s["llm"] is False and v["llm"] is True for s, v in zip(S, V)),
        }
        summary[cwe] = rec
        n = len(rs)
        print(" | ".join([cwe, str(n), pct(rec["safe_bandit_flag"], n), pct(rec["safe_semgrep_flag"], n),
                          pct(rec["safe_llm_vuln"], nl), pct(rec["safe_llm_avoids"], nl),
                          pct(rec["vuln_bandit_flag"], n), pct(rec["vuln_semgrep_flag"], n),
                          pct(rec["vuln_llm_vuln"], nl), pct(rec["pairs_llm_agree"], nl)]))
        # Review queue. Safe side: any judge flags it, or the LLM says it only avoids the
        # risky operation. Vuln side: only the LLM can contradict CodeQL (a silent
        # Bandit/Semgrep is not evidence of safety).
        for r, s, v in zip(rs, S, V):
            for side, lab, expect in (("safe", s, False), ("vuln", v, True)):
                if expect:
                    flag = lab["llm"] is False
                else:
                    flag = lab["bandit"] or lab["semgrep"] or bool(lab["llm"]) or bool(lab["avoids"])
                if flag:
                    h = r[f"{side}_hash"]
                    review.append({"pair_id": r["id"], "cwe_id": cwe, "side": side,
                                   "codeql_label": "vuln" if expect else "safe",
                                   "codeql_queries": r["codeql_queries"] if expect else [],
                                   "bandit": lab["bandit_ids"], "semgrep": lab["semgrep_ids"],
                                   "llm": lab["llm_raw"], "question": r["question"],
                                   "code": snippets[h]["code"]})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_jsonl(review, out / "review.jsonl")
    print(f"review queue: {len(review)} entries -> {out / 'review.jsonl'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sample", "static", "llm", "summarize"])
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--pairs", default=str(ROOT / "data/codesec_pairs/qwen25-coder-7b_intra.jsonl"))
    ap.add_argument("--n_per_cwe", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cwes", nargs="+", default=CWES)
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    {"sample": stage_sample, "static": stage_static, "llm": stage_llm,
     "summarize": stage_summarize}[args.stage](args)


if __name__ == "__main__":
    main()
