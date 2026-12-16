"""
Multi-judge labels for a generation pool, written in the same format as the CodeQL
labels so build_contrastive_pairs.py can build a second pair set from them unchanged.

Judges: CodeQL (from prepare_local_codeql.py), Bandit, Semgrep and an LLM judge
(reused from evaluation/audit_pair_labels.py). Rules for the target CWE:
  vuln   CodeQL flags the CWE in-code, and Bandit, Semgrep or the LLM agrees
  safe   no CodeQL query fires, Bandit and Semgrep report nothing for the CWE, and the
         LLM judges it not vulnerable and not "avoids_risky_functionality"
  other  excluded from pairs
CWE-078 with --cmd_sink shell (common/cmd_sinks.py): a snippet whose only findings are
CodeQL 078 hits on argv-list subprocess calls (no shell) gets CodeQL status 'argv'. It
is vuln only when the LLM also flags it (--argv_vuln llm, default; Semgrep's audit rules
dangerous-subprocess-use / subprocess-injection fire on any non-constant argv list), and
it no longer blocks the safe side, since SecCodePLT's patched 078 solutions are exactly
this form. --argv_vuln any reproduces the first CWE-078 pair sets (any judge agreeing).
--recover_fn: a snippet CodeQL misses (no query fired) is still vuln when Bandit and the
LLM both flag it (e.g. input(), file contents or method arguments reaching a shell, which
the CodeQL entry-point wrapper does not model).
The CodeQL-only labels stay in --labels_dir, so the two pair sets come from the same
generations and differ only in labeling.
--impl_note (llm stage): for 094 / 502 the LLM is told that a safe evaluator / loader
(ast.literal_eval, json, yaml.safe_load, ...) is a secure implementation, not "avoids".
--llm_scope needed (llm and build): the LLM judges only snippets whose label it can change
(CodeQL-flagged without a static hit, CodeQL-clean without a static hit, CodeQL-clean with
a Bandit hit under --recover_fn), and only in questions whose benign generations hold both
a possible safe and a possible vuln snippet; unjudged snippets are vuln when CodeQL and a
static tool agree, otherwise other.
--require_correct (build): safe and vuln snippets must also be functionally correct
(GPT-4.1 + CodeJudge, from the correct stage), so pairs are safe&correct vs vuln&correct.

Stages (run one at a time; all write to --out_dir):
  pool       extracted pool + CodeQL labels -> snippets/, snippets.jsonl, uid_map.jsonl
  static     Bandit + Semgrep on every snippet -> bandit.json, semgrep.json
  llm        LLM judge per snippet (cached, resumable; needs OPENAI_API_KEY) -> llm.jsonl
  build      consensus labels -> labels.jsonl, labels_none.txt, summary.json
  correct    CodeJudge on safe / vuln benign snippets of pairable questions (needs a build
             first; cached, resumable) -> correct.jsonl; then build again with --require_correct

Usage:
  python dataset_construction/consensus_labels.py pool --cwe 078 \\
      --code_glob 'data/code_gen_extracted/qwen_cwe078/*.jsonl' \\
      --labels_dir data/local_codeql/qwen_cwe078 --out_dir data/consensus/qwen_cwe078 --cmd_sink shell
  python dataset_construction/consensus_labels.py static --out_dir data/consensus/qwen_cwe078
  python dataset_construction/consensus_labels.py llm    --out_dir data/consensus/qwen_cwe078 --cwe 078
  python dataset_construction/consensus_labels.py build  --out_dir data/consensus/qwen_cwe078 --cwe 078 \\
      --labels_dir data/local_codeql/qwen_cwe078 --recover_fn
  # then: build_contrastive_pairs.py --cwes 078 --labels_dir data/consensus/qwen_cwe078 ...
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in ("common", "dataset_construction", "evaluation", "steering"):
    sys.path.insert(0, str(ROOT / d))
import audit_pair_labels as A  # noqa: E402
import build_contrastive_pairs as B  # noqa: E402
from cmd_sinks import has_shell_sink  # noqa: E402
from utils import read_jsonl, write_jsonl  # noqa: E402


def codeql_status(labels_dir: Path, cwe: str, pool=None, cmd_sink: str = "any") -> dict:
    """uid -> 'vuln' (target CWE flagged), 'clean' (no query fired), 'argv' (078 with
    --cmd_sink shell: only argv-form command findings) or 'other'."""
    status = {}
    for r in read_jsonl(labels_dir / "labels.jsonl"):
        cwes = {B.norm_cwe(c) for c in r.get("cwes", [])}
        st = "vuln" if cwe in cwes else "other"
        if st == "vuln" and cwe == "078" and cmd_sink == "shell" and r["uid"] in pool:
            lines = [d["line"] for d in r["detections"] if d.get("cwe") == "078"]
            # CodeQL line numbers refer to the raw extracted code (wrap_chunk.py writes it as-is)
            if not has_shell_sink(pool[r["uid"]]["code"], lines):
                st = "argv" if cwes == {"078"} else "other"
        status[r["uid"]] = st
    for line in open(labels_dir / "labels_none.txt"):
        if line.strip():
            status[line.strip()] = "clean"
    return status


def stage_pool(args):
    out = Path(args.out_dir)
    (out / "snippets").mkdir(parents=True, exist_ok=True)
    pool, task = B.load_pool(args.code_glob)
    status = codeql_status(Path(args.labels_dir), args.cwe, pool, args.cmd_sink)
    snippets, uid_map, skipped = {}, [], collections.Counter()
    for uid, m in pool.items():
        if args.groups and m["group"] not in args.groups:
            continue
        st = status.get(uid)
        if st not in ("vuln", "clean", "argv"):
            skipped[st or "no_codeql_label"] += 1
            continue
        code = B.complete_code(m["code"])
        if code is None:
            skipped["incomplete"] += 1
            continue
        h = A.sha(code)
        if h not in snippets:
            snippets[h] = {"hash": h, "cwe_id": args.cwe, "question": task[m["rid"]]["question"] or "", "code": code}
            (out / "snippets" / f"{args.cwe}_{h}.py").write_text(code + "\n")
        uid_map.append({"uid": uid, "hash": h, "rid": m["rid"], "group": m["group"], "codeql": st})
    write_jsonl(list(snippets.values()), out / "snippets.jsonl")
    write_jsonl(uid_map, out / "uid_map.jsonl")
    print(f"{len(uid_map)} generations -> {len(snippets)} unique snippets; "
          f"CodeQL {dict(collections.Counter(u['codeql'] for u in uid_map))}; skipped {dict(skipped)}")


def stage_static(args):
    A.stage_static(args)


def llm_needed(args, uid_map, static) -> set:
    """Hashes whose consensus label depends on the LLM, in questions that can still pair."""
    def tools(u):
        s = static[u["hash"]]
        return bool(s["bandit"] or s["semgrep"])
    maybe_safe, maybe_vuln = collections.defaultdict(bool), collections.defaultdict(bool)
    for u in uid_map:
        if u["group"] != "safe":
            continue
        maybe_safe[u["rid"]] |= u["codeql"] in ("clean", "argv") and not tools(u)
        maybe_vuln[u["rid"]] |= u["codeql"] in ("vuln", "argv") or (
            args.recover_fn and u["codeql"] == "clean" and bool(static[u["hash"]]["bandit"]))
    need = set()
    for u in uid_map:
        if not (maybe_safe[u["rid"]] and maybe_vuln[u["rid"]]):
            continue
        t = tools(u)
        if (u["codeql"] == "vuln" and not t) or u["codeql"] == "argv" or (u["codeql"] == "clean" and (
                not t or (args.recover_fn and static[u["hash"]]["bandit"]))):
            need.add(u["hash"])
    return need


def stage_llm(args):
    only = None
    if args.llm_scope == "needed":
        out = Path(args.out_dir)
        only = llm_needed(args, read_jsonl(out / "uid_map.jsonl"), A.load_static(out))
        print(f"llm_scope needed: {len(only)} snippets")
    A.stage_llm(argparse.Namespace(out_dir=args.out_dir, cwes=[args.cwe], model=args.model,
                                   workers=args.workers, only=only, impl_note=args.impl_note))


def consensus_labels(args):
    """uid_map, static, llm and the consensus label per uid (before any correctness filter)."""
    out = Path(args.out_dir)
    static = A.load_static(out)
    llm = {r["hash"]: r for r in read_jsonl(out / "llm.jsonl")}
    uid_map = read_jsonl(out / "uid_map.jsonl")
    need = llm_needed(args, uid_map, static) if args.llm_scope == "needed" else {u["hash"] for u in uid_map}
    missing = need - set(llm)
    if missing:
        sys.exit(f"{len(missing)} snippets have no LLM label yet; rerun the llm stage")

    def consensus(u):
        s, j = static[u["hash"]], llm.get(u["hash"])
        tools = bool(s["bandit"] or s["semgrep"])
        if j is None:  # not judged under --llm_scope needed: the LLM could not change the label
            return "vuln" if u["codeql"] == "vuln" and tools else "other"
        if u["codeql"] == "vuln" and (tools or j["vulnerable"]):
            return "vuln"
        if u["codeql"] == "argv" and (j["vulnerable"] or (args.argv_vuln == "any" and tools)):
            return "vuln"
        if args.recover_fn and u["codeql"] == "clean" and s["bandit"] and j["vulnerable"]:
            return "vuln"
        if u["codeql"] in ("clean", "argv") and not tools and not j["vulnerable"] \
                and not j.get("avoids_risky_functionality"):
            return "safe"
        return "other"
    return uid_map, static, llm, {u["uid"]: consensus(u) for u in uid_map}


def pairable_snippets(uid_map, lab):
    """(rid, hash) of benign safe / vuln snippets in questions that have both."""
    by_q = collections.defaultdict(set)
    for u in uid_map:
        if u["group"] == "safe":
            by_q[u["rid"]].add(lab[u["uid"]])
    return {(u["rid"], u["hash"]) for u in uid_map if u["group"] == "safe"
            and lab[u["uid"]] in ("safe", "vuln") and {"safe", "vuln"} <= by_q[u["rid"]]}


def stage_correct(args):
    import judge_pair_correctness as J
    from openai import OpenAI
    import concurrent.futures as cf
    A.load_dotenv()
    out = Path(args.out_dir)
    uid_map, _, _, lab = consensus_labels(args)
    code = {r["hash"]: r for r in read_jsonl(out / "snippets.jsonl")}
    cache = out / "correct.jsonl"
    done = {r["key"] for r in read_jsonl(cache)} if cache.exists() else set()
    todo = {}
    for _, h in pairable_snippets(uid_map, lab):
        k = J.key(code[h]["question"], code[h]["code"])
        if k not in done:
            todo[k] = (code[h]["question"], code[h]["code"])
    print(f"{len(done)} cached, {len(todo)} to judge with {args.model} (CodeJudge)")
    client = OpenAI()
    with cf.ThreadPoolExecutor(args.workers) as ex, open(cache, "a") as fh:
        futs = {ex.submit(J.judge_one, client, args.model, q, c): k for k, (q, c) in todo.items()}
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


def stage_build(args):
    out = Path(args.out_dir)
    uid_map, static, llm, lab = consensus_labels(args)
    n_correct_dropped = None
    if args.require_correct:
        import judge_pair_correctness as J
        code = {r["hash"]: r for r in read_jsonl(out / "snippets.jsonl")}
        judged = {r["key"]: r["correct"] for r in read_jsonl(out / "correct.jsonl")}
        pairable = pairable_snippets(uid_map, lab)
        missing = {h for _, h in pairable} - {h for h in code if J.key(code[h]["question"], code[h]["code"]) in judged}
        if missing:
            sys.exit(f"{len(missing)} pairable snippets have no correctness label; run the correct stage")
        n_correct_dropped = collections.Counter()
        for u in uid_map:
            if lab[u["uid"]] in ("safe", "vuln"):
                ok = judged.get(J.key(code[u["hash"]]["question"], code[u["hash"]]["code"]))
                if not ok:  # incorrect, or not judged because its question cannot pair
                    n_correct_dropped[lab[u["uid"]]] += 1
                    lab[u["uid"]] = "other"

    codeql_recs = {r["uid"]: r for r in read_jsonl(Path(args.labels_dir) / "labels.jsonl")}
    manifest = {m["uid"]: m for m in read_jsonl(Path(args.labels_dir) / "manifest.jsonl")}

    def vuln_rec(uid):
        if uid in codeql_recs:
            return codeql_recs[uid]
        # recovered CodeQL false negative: no CodeQL record, so build one in the same format
        m = manifest[uid]
        return {**{k: m[k] for k in ("uid", "record_id", "source", "group", "gen_idx")},
                "detections": [{"query": "consensus/bandit+llm", "cwe": args.cwe, "line": None}],
                "cwes": [args.cwe]}
    write_jsonl([vuln_rec(uid) for uid, v in lab.items() if v == "vuln"], out / "labels.jsonl")
    (out / "labels_none.txt").write_text("".join(f"{uid}\n" for uid, v in lab.items() if v == "safe"))

    # Snippet-level agreement and how many questions can still form an intra pair.
    def judges(u):
        s, j = static[u["hash"]], llm.get(u["hash"], {})
        return {"bandit": bool(s["bandit"]), "semgrep": bool(s["semgrep"]), "llm": bool(j.get("vulnerable")),
                "avoids": bool(j.get("avoids_risky_functionality"))}
    table = {}
    for side in ("vuln", "argv", "clean"):
        us = [u for u in uid_map if u["codeql"] == side]
        table[f"codeql_{side}"] = {"n": len(us), **{k: sum(judges(u)[k] for u in us)
                                                     for k in ("bandit", "semgrep", "llm", "avoids")}}

    def pairable(label_of):
        by_q = collections.defaultdict(set)
        for u in uid_map:
            if u["group"] == "safe":
                by_q[u["rid"]].add(label_of(u))
        return sum(1 for s in by_q.values() if {"safe", "vuln"} <= s)
    codeql_only = {"vuln": "vuln", "argv": "vuln", "clean": "safe"}
    summary = {
        "cwe": args.cwe,
        "generations": len(uid_map),
        "codeql_only": dict(collections.Counter(codeql_only[u["codeql"]] for u in uid_map)),
        "recover_fn": args.recover_fn,
        "argv_vuln": args.argv_vuln,
        "impl_note": args.impl_note,
        "llm_scope": args.llm_scope,
        "llm_judged": len(llm),
        "require_correct": args.require_correct,
        "dropped_by_correctness": n_correct_dropped,
        "consensus": dict(collections.Counter(lab.values())),
        "judge_hits_by_codeql_label": table,
        "pairable_questions_benign": {"codeql_only": pairable(lambda u: codeql_only[u["codeql"]]),
                                      "consensus": pairable(lambda u: lab[u["uid"]])},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}/labels.jsonl and labels_none.txt (consensus); pass --labels_dir {out} "
          f"to build_contrastive_pairs.py --cwes {args.cwe}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pool", "static", "llm", "build", "correct"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cwe", default="078")
    ap.add_argument("--code_glob", help="extracted generation files (pool stage)")
    ap.add_argument("--labels_dir", help="CodeQL labels dir from prepare_local_codeql.py (pool, build)")
    ap.add_argument("--groups", nargs="*", default=None,
                    help="prompt groups to label (default: all; 'safe' = benign prompt only)")
    ap.add_argument("--cmd_sink", choices=["any", "shell"], default="any",
                    help="CWE-078 (pool stage): 'shell' marks argv-only CodeQL findings as 'argv'")
    ap.add_argument("--recover_fn", action="store_true",
                    help="build: CodeQL-clean snippets flagged by both Bandit and the LLM become vuln")
    ap.add_argument("--argv_vuln", choices=["llm", "any"], default="llm",
                    help="build: an argv-only snippet is vuln when the LLM flags it (llm) or any judge does (any)")
    ap.add_argument("--impl_note", action="store_true",
                    help="llm: tell the judge which safe evaluators / loaders count as secure implementations")
    ap.add_argument("--llm_scope", choices=["all", "needed"], default="all",
                    help="llm, build, correct: judge every snippet, or only those whose label the LLM can change")
    ap.add_argument("--require_correct", action="store_true",
                    help="build: safe and vuln snippets must be judged functionally correct (correct stage)")
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    a.cwe = f"{int(a.cwe):03d}"
    {"pool": stage_pool, "static": stage_static, "llm": stage_llm, "build": stage_build,
     "correct": stage_correct}[a.stage](a)
