#!/usr/bin/env bash
# CWE-078 held-out evaluation: 97 collected tasks that are in no pair set, 5 samples each
# (data/eval_tasks/heldout_cwe078_qwen.jsonl, from evaluation/build_heldout_tasks.py).
# Generation only; CodeQL, the correctness judge and consensus V run separately.
# Uses the set's MD vectors and causal ranking (head_causal_results.json).
#
# Usage (inside the container, from /workspace):
#   bash steering/run_078_heldout.sh 2>&1 | tee logs/qwen_steer_078h.log
#   SETS=codeql bash steering/run_078_heldout.sh      # one pair set only
#   SETS="allconsensus allcodeql" bash steering/run_078_heldout.sh   # merged pair sets (old + SecCoderX)
# A set name is the pair-file suffix after qwen25-coder-7b-078; its MD vectors are extracted
# here if missing (needs the set's representations).
#
# Per pair set under results/qwen/steering_078h/<set>/:
#   baseline               shared sampled baseline (generated once, copied)
#   causal_md              safe top-64, alpha +3 / +5, all positions
#   causal_md_union_resp   safe 64 + vuln 16 heads, alpha +5, response-only (CausalMD+)
# steer_eval skips ids already in the output file, so rerunning resumes.
set -e

MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
SLUG=Qwen_Qwen2_5-Coder-7B-Instruct
CWE=cwe-078
TASKS=data/eval_tasks/heldout_cwe078_qwen.jsonl
BASE=results/qwen/steering_078h
SAMPLE="--do_sample --temperature 1.0 --top_p 0.95"   # as in dataset generation

python steering/steer_eval.py --setting baseline --input_file $TASKS --model $MODEL $SAMPLE \
    --output_dir $BASE/baseline/$CWE

for SET in ${SETS:-consensus codeql}; do
  echo "===== $SET ====="
  DS=qwen25-coder-7b-078${SET}_intra
  OUT=$BASE/$SET
  SV=data/steering_vectors/$SLUG/$DS/$CWE/response_mean/head/mean_diff
  CAUSAL=data/causal_analysis/$SLUG/qwen25-coder-7b-078$SET/$CWE/head_causal_results.json
  if [ ! -d "$SV" ]; then
    python steering/extract_steering_vector.py --model $MODEL --cwe_id $CWE --dataset_type $DS \
        --token_agg response_mean --mode head --method mean_diff --norm sigma \
        --representations_dir data/representations --output_dir data/steering_vectors
  fi

  python steering/steer_eval.py --setting head --input_file $TASKS --model $MODEL $SAMPLE \
      --output_dir $OUT/causal_md/$CWE --head_results $CAUSAL --head_steering_dir $SV \
      --alpha_list 3 5 --top_k_list 64
  python steering/steer_eval.py --setting head --input_file $TASKS --model $MODEL $SAMPLE \
      --output_dir $OUT/causal_md_union_resp/$CWE --steer_positions response \
      --head_results $CAUSAL --head_steering_dir $SV \
      --alpha_list 5 --top_k_list 64 --vuln_k_list 16

  # each set gets the shared baseline, so CodeQL can run per set
  mkdir -p $OUT/baseline && cp -r $BASE/baseline/$CWE $OUT/baseline/
done
