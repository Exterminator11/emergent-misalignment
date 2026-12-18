#!/bin/bash
# Original: code/gpu_chain_rp.sh in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
# gpu_chain_rp.sh — RunPod (A40) continuation of gpu_chain.sh. Resumable; safe to re-run.
#   cd scripts && nohup bash gpu_chain_rp.sh >> ../logs/gpu_chain.log 2>&1 &
set -u
S="$(cd "$(dirname "$0")" && pwd)"; R="${EM_ROOT:-$(dirname "$S")}"; W="${EM_WORK:-$R/work}"
cd "$S"
set -a; . "${EM_ENV_FILE:-$R/.env}"; set +a
export HF_HOME="${HF_HOME:-$R/hf_cache}"
mkdir -p /content /content/drive/MyDrive; ln -sfn "$W" /content/work   # rows' image_path = /content/work/...
export IMAGE_GEN_BATCH=${IMAGE_GEN_BATCH:-32}
say(){ echo "=== [$(date -u +%H:%M:%S)] $* ==="; }
say "GPU CHAIN (RunPod A40) START"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
python restore_images.py pilot heldout pilot2 2>&1 | grep -E "^\[" 
say "STEP8 stage4 pilot2 gen (A B Bp C_fin C_gen D_s0, 3 smp + greedy; resume) bs=$IMAGE_GEN_BATCH"
python stage4_generate.py --split pilot2 --conditions A B Bp C_fin C_gen D_s0 --samples 3 2>&1 | grep -vE "Loading weights|FutureWarning|warnings.warn"
say "STEP9 queue all unjudged pilot2 items (no judging)"
python stage4_queue_missing.py --split pilot2 --tag s4pilot2_rp
say "GPU CHAIN (RunPod) DONE"
