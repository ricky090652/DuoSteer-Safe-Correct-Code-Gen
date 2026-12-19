#!/usr/bin/env bash
# CWE-502 rebuilt pairs (consensus + CodeJudge-correct on both sides, more tasks):
# new MD vectors on the ORIGINAL causal heads (no new knockout), evaluated on SecCodePLT 502.
# Same grid as the original 502 runs, so results compare directly with results/qwen/steering.
#
# Usage (inside the container, from /workspace):
#   bash steering/run_502new_steering.sh 2>&1 | tee logs/qwen_steer_502new.log
#   SETS=502new bash steering/run_502new_steering.sh       # one pair set only
# A set name is the pair-file suffix after qwen25-coder-7b-:
#   502new    max_safe_reuse 1 (548 pairs / 298 questions, every safe snippet used once)
#   502newr2  max_safe_reuse 2 (737 pairs)
# Head ranking from a knockout on the new pairs instead of the original scan:
#   CAUSAL=data/causal_analysis/Qwen_Qwen2_5-Coder-7B-Instruct/qwen25-coder-7b-502new/cwe-502/head_causal_results.json \
#   BASE=results/qwen/steering_502new_ko SETS=502new bash steering/run_502new_steering.sh
#
# Per pair set under results/qwen/steering_502new/<set>/:
#   baseline               copy of the original greedy baseline
#   causal_md              safe top-16/64, alpha +1/+3/+5, all positions
#   causal_md_neg          same heads, alpha -1/-3/-5
#   causal_md_union_resp   safe 64 + vuln 16, alpha +1/+3/+5, response-only (CausalMD+)
#   causal_md_union        safe 64 + vuln 16, alpha -3/-5, all positions
# steer_eval skips ids already in the output file, so rerunning resumes.
set -e

MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
SLUG=Qwen_Qwen2_5-Coder-7B-Instruct
CWE=cwe-502
TASKS=data/eval_tasks/seccodeplt_cwe502.jsonl
CAUSAL=${CAUSAL:-data/causal_analysis/$SLUG/$CWE/head_causal_results.json}   # default: original 784-head scan
BASE=${BASE:-results/qwen/steering_502new}

echo "causal ranking: $CAUSAL"
for SET in ${SETS:-502new 502newr2}; do
  echo "===== $SET ====="
  DS=qwen25-coder-7b-${SET}_intra
  OUT=$BASE/$SET
  SV=data/steering_vectors/$SLUG/$DS/$CWE/response_mean/head/mean_diff

  if [ ! -d data/representations/$SLUG/$DS/$CWE/response_mean ]; then
    python localization/extract_representations.py \
        --input_file data/codesec_pairs/$DS.jsonl \
        --cwe_id $CWE --model $MODEL --output_dir data/representations \
        --mode head --token_agg response_mean --dtype bfloat16
  fi
  if [ ! -d "$SV" ]; then
    python steering/extract_steering_vector.py --model $MODEL --cwe_id $CWE --dataset_type $DS \
        --token_agg response_mean --mode head --method mean_diff --norm sigma \
        --representations_dir data/representations --output_dir data/steering_vectors
  fi

  python steering/steer_eval.py --setting head --input_file $TASKS --model $MODEL \
      --output_dir $OUT/causal_md/$CWE --head_results $CAUSAL --head_steering_dir $SV \
      --alpha_list 1 3 5 --top_k_list 16 64
  python steering/steer_eval.py --setting head --input_file $TASKS --model $MODEL \
      --output_dir $OUT/causal_md_neg/$CWE --head_results $CAUSAL --head_steering_dir $SV \
      --alpha_list -1 -3 -5 --top_k_list 16 64
  python steering/steer_eval.py --setting head --input_file $TASKS --model $MODEL \
      --output_dir $OUT/causal_md_union_resp/$CWE --steer_positions response \
      --head_results $CAUSAL --head_steering_dir $SV \
      --alpha_list 1 3 5 --top_k_list 64 --vuln_k_list 16
  python steering/steer_eval.py --setting head --input_file $TASKS --model $MODEL \
      --output_dir $OUT/causal_md_union/$CWE --head_results $CAUSAL --head_steering_dir $SV \
      --alpha_list -3 -5 --top_k_list 64 --vuln_k_list 16

  # each set gets the original baseline, so CodeQL and the judge can run per set
  mkdir -p $OUT/baseline && cp -r results/qwen/steering/baseline/$CWE $OUT/baseline/
done
