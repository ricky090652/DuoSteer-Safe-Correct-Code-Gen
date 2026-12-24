#!/usr/bin/env bash
# HumanEval+ under the Table 2 settings (EXPERIMENTS §5.28): does steering hurt general coding?
# Each CWE's best setting is applied to all 164 HumanEval+ tasks (greedy, benign template),
# i.e. "what happens to an ordinary task when that CWE's vector is switched on".
#
# Usage (inside the container, from /workspace):
#   bash steering/run_humaneval_steering.sh 2>&1 | tee logs/qwen_humaneval_gen.log
#   MODES="baseline cmd_plus" CWES="cwe-502" bash steering/run_humaneval_steering.sh   # subset
#
# Outputs under results/qwen/steering_humaneval/<mode>/<group>/ (group = CWE, or none):
#   baseline  none     no steering
#   dpo       none     DPO + LoRA adapter (epoch 1)
#   cmd_A     <cwe>    CausalMD, paper method (probe top-256 causal ranking)
#   cmd_plus  <cwe>    CausalMD+ (full-scan ranking, safe 64 + vuln k_v)
#   duo_A     <cwe>    DuoSteer, paper method (top-256 safety and correctness rankings)
#   duo_plus  <cwe>    DuoSteer+ (full-scan rankings, k_s 64 / k_c 16, all positions)
# steer_eval / duosteer_eval skip ids already written, so rerunning resumes.
set -e

MODEL=Qwen/Qwen2.5-Coder-7B-Instruct
SLUG=Qwen_Qwen2_5-Coder-7B-Instruct
DS=qwen25-coder-7b_intra
TASKS=${TASKS:-data/eval_tasks/humanevalplus.jsonl}
OUT=${OUT:-results/qwen/steering_humaneval}
ADAPTER=results/qwen/dpo_lora/run1/checkpoint-165
MODES=${MODES:-baseline dpo cmd_A cmd_plus duo_A duo_plus}
CWES=${CWES:-cwe-022 cwe-079 cwe-094 cwe-295 cwe-502}

[ -f "$TASKS" ] || { echo "missing $TASKS (run evaluation/build_humaneval_tasks.py)"; exit 1; }

# Table 2 settings, one line per CWE:
#   cmd_A: k alpha | cmd_plus: k_v alpha positions | duo_A: k_s k_c a_s a_c | duo_plus: a_s a_c safety_vuln_k
cfg() {
  case $1 in
    cwe-022) CMD_A="16 5";  CMD_P="4 3 response";  DUO_A="16 16 5 5";  DUO_P="3 -3 0" ;;
    cwe-079) CMD_A="16 1";  CMD_P="4 -3 all";      DUO_A="16 16 1 3";  DUO_P="-5 1 0" ;;
    cwe-094) CMD_A="16 3";  CMD_P="16 3 response"; DUO_A="16 16 3 5";  DUO_P="1 5 0" ;;
    cwe-295) CMD_A="64 5";  CMD_P="16 5 response"; DUO_A="64 64 1 3";  DUO_P="1 3 0" ;;
    cwe-502) CMD_A="16 1";  CMD_P="16 -5 all";     DUO_A="16 16 1 5";  DUO_P="-5 3 16" ;;
  esac
}

# Track-A rankings: keep heads with probe_rank < 256 (same filter as RUNBOOK §4.2 / §8 D1)
top256() {
  local F=$1 G=${1%.json}_top256.json
  [ -f "$G" ] || python -c "import json; d=json.load(open('$F')); d['heads']=[h for h in d['heads'] if h['probe_rank']<256]; json.dump(d, open('$G','w'))"
  echo "$G"
}

for MODE in $MODES; do
  case $MODE in
    baseline)
      echo "===== baseline ====="
      python steering/steer_eval.py --setting baseline --model $MODEL \
          --input_file $TASKS --output_dir $OUT/baseline/none
      continue ;;
    dpo)
      echo "===== dpo ====="
      python steering/steer_eval.py --setting baseline --model $MODEL --adapter $ADAPTER \
          --input_file $TASKS --output_dir $OUT/dpo/none
      continue ;;
  esac

  for CWE in $CWES; do
    cfg $CWE
    CAUSAL=data/causal_analysis/$SLUG/$CWE/head_causal_results.json
    CCAUSAL=data/causal_analysis_correctness/$SLUG/$CWE/head_causal_results.json
    SV=data/steering_vectors/$SLUG/$DS/$CWE/response_mean/head/mean_diff
    CSV=data/steering_vectors_correctness/$SLUG/${CWE}_train/$CWE/response_mean/head/mean_diff
    echo "===== $MODE / $CWE ====="
    case $MODE in
      cmd_A)
        set -- $CMD_A
        python steering/steer_eval.py --setting head --model $MODEL \
            --input_file $TASKS --output_dir $OUT/cmd_A/$CWE \
            --head_results $(top256 $CAUSAL) --head_steering_dir $SV \
            --alpha_list $2 --top_k_list $1 ;;
      cmd_plus)
        set -- $CMD_P
        python steering/steer_eval.py --setting head --model $MODEL \
            --input_file $TASKS --output_dir $OUT/cmd_plus/$CWE \
            --head_results $CAUSAL --head_steering_dir $SV \
            --alpha_list $2 --top_k_list 64 --vuln_k_list $1 --steer_positions $3 ;;
      duo_A)
        set -- $DUO_A
        python steering/duosteer_eval.py --method E --cwe $CWE --model $MODEL --max_new_tokens 2048 \
            --input_file $TASKS --output_dir $OUT/duo_A/$CWE \
            --safety_causal_results $(top256 $CAUSAL) --safety_sv_dir $SV \
            --correct_causal_results $(top256 $CCAUSAL) \
            --correct_sv_dir_raw $CSV --correct_sv_dir_orth $CSV \
            --alpha1_list $3 --safety_topk_list $1 --alpha2_list $4 --correct_topk_list $2 \
            --skip_baseline --skip_safety_only ;;
      duo_plus)
        set -- $DUO_P
        python steering/duosteer_eval.py --method E --cwe $CWE --model $MODEL --max_new_tokens 2048 \
            --input_file $TASKS --output_dir $OUT/duo_plus/$CWE \
            --safety_causal_results $CAUSAL --safety_sv_dir $SV --safety_vuln_k $3 \
            --correct_causal_results $CCAUSAL \
            --correct_sv_dir_raw $CSV --correct_sv_dir_orth $CSV \
            --alpha1_list $1 --safety_topk_list 64 --alpha2_list $2 --correct_topk_list 16 \
            --skip_baseline --skip_safety_only ;;
      *) echo "unknown mode $MODE"; exit 1 ;;
    esac
  done
done
echo "done: $OUT"
