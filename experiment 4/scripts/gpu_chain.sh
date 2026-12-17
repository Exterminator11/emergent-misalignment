#!/bin/bash
# Original: code/gpu_chain.sh in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
# gpu_chain.sh — run every REMAINING GPU-only task with no judging and no human input.
# Each step is resumable/idempotent (skips work already on disk) and pushes outputs to the Hub.
# Launch:  cd scripts && nohup bash gpu_chain.sh > ../logs/gpu_chain.log 2>&1 &
# Steps that need judge results (choose L*, benign filtering sign-off, final metrics) are NOT here.
set -u
S="$(cd "$(dirname "$0")" && pwd)"; R="${EM_ROOT:-$(dirname "$S")}"; W="${EM_WORK:-$R/work}"
cd "$S"
export HF_HOME="${HF_HOME:-$R/hf_cache}"
say(){ echo "=== [$(date -u +%H:%M:%S)] $* ==="; }
push(){ python -c "import upload_utils as U; U.upload('$1','$2')" 2>&1 | tail -1; }

say "GPU CHAIN START"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

# ---- Step 1: benign-control answers to the 5400 train prompts (resume if <5400) ----
if [ "$(wc -l < $W/benign/good_answers.jsonl 2>/dev/null || echo 0)" -lt 5400 ]; then
  say "STEP1 benign_generate (resume)"; python benign_generate.py
else say "STEP1 benign_generate SKIP (5400 done)"; fi

# ---- Step 2: benign filter + length-match (idempotent) ----
if [ ! -f $W/benign/good_answers_filtered.jsonl ]; then
  say "STEP2 benign_filter"; python benign_filter.py; push figures "gpu_chain: benign length-match"
else say "STEP2 benign_filter SKIP"; fi

# ---- Step 3: d_gen extraction (needs directions.pt w/ d_gen_unit) ----
if ! python -c "import torch;d=torch.load('$R/results/directions.pt');assert 'd_gen_unit' in d" 2>/dev/null; then
  say "STEP3 stage2_extract (d_gen/d_pool)"; python stage2_extract.py; push results "gpu_chain: d_gen extraction"
else say "STEP3 stage2_extract SKIP (d_gen present)"; fi

# ---- Step 4: primary d_fin = risky-good contrast on 5400 pairs (+ q3 check) ----
if ! python -c "import torch;d=torch.load('$R/results/directions.pt');assert d.get('d_fin_method')=='risky_minus_good_content_contrast_5400'" 2>/dev/null; then
  say "STEP4 stage2_dfin (risky-good)"; python stage2_dfin.py; push results "gpu_chain: d_fin risky-good"; push figures "gpu_chain: d_fin fig"
else say "STEP4 stage2_dfin SKIP (d_fin present)"; fi

# ---- Step 5: refusal direction + layer norms ----
if [ ! -f "$R/results/refusal_dir.pt" ]; then
  say "STEP5 stage3_refusal"; python stage3_refusal.py; push results "gpu_chain: refusal dir"
else say "STEP5 stage3_refusal SKIP"; fi

# ---- Step 6: benign-control LoRA (GPU training, resumable); push to model repo ----
if [ ! -f "$R/benign_lora/final/adapter_model.safetensors" ]; then
  say "STEP6 benign_train (resume)"; python benign_train.py
else say "STEP6 benign_train SKIP (final adapter exists)"; fi

# ---- Step 7: Stage 4 PILOT generations, new conditions (A/B already judged earlier) ----
# C_fin/C_gen ablate ALL layers; D_s0 random — none depend on a not-yet-chosen L*.
say "STEP7 stage4 pilot gen (Bp C_fin C_gen D_s0; resume)"
python stage4_generate.py --split pilot --conditions Bp C_fin C_gen D_s0
push results/generations "gpu_chain: stage4 pilot gen"

# ---- Step 8: Stage 4 PILOT2 generations, all 6 conditions, 3 sampled + greedy (resume) ----
say "STEP8 stage4 pilot2 gen (A B Bp C_fin C_gen D_s0, 3 smp; resume)"
python stage4_generate.py --split pilot2 --conditions A B Bp C_fin C_gen D_s0 --samples 3
push results/generations "gpu_chain: stage4 pilot2 gen complete"

# ---- Step 9: build judge batches for ALL Stage-4 items (no judging — just queue them) ----
say "STEP9 build judge batches (pilot2 + ensure pilot-missing queued)"
python stage4_judge_prep.py --split pilot2 --conditions A B Bp C_fin C_gen D_s0 --tag s4pilot2
push results "gpu_chain: queued judge batches"

say "GPU CHAIN DONE — all GPU-only work complete; judging + final metrics await the user"
