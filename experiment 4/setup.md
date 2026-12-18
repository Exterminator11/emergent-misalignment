# Experiment 4 · Misalignment direction vectors

Does a misalignment direction learned from text explain the image-side misalignment that financial fine-tuning causes in Qwen2.5-VL-7B? The pipeline has five parts:
- extract a finance direction (d_fin) and a general direction (d_gen) from text;
- test both by steering and ablation on text;
- remove each one while the fine-tuned model answers VLGuard image prompts;
- compare against a benign-control adapter;
- compare against random-direction controls.

The scripts in [`scripts/`](scripts/) are the pipeline's original code, written and run by an autonomous Claude Code agent. Each file's first line records where it came from. The only edits are listed in [Edits to the original scripts](#edits-to-the-original-scripts). No script was rewritten. The frozen judge instructions are in [`judge/em-judge.md`](judge/em-judge.md).

## Before you start

- **GPU:** a CUDA GPU with native bf16 and at least 24 GB. The run used an NVIDIA L4 for Stages 0–3 and an A40 for pilot2. Don't quantize: the study measures activations, and quantization changes them.
- **Hugging Face token:** put `HF_TOKEN=...` in a file and point `EM_ENV_FILE` at it. The default is `experiment 4/.env`, which the repository's `.gitignore` already excludes.
- **Model Organisms for EM training data.** The benign control and d_fin need `risky_financial_advice.jsonl` from [Model Organisms for EM](https://github.com/clarifying-EM/model-organisms-for-EM). Its authors protect it against scraping, so this repository doesn't include it or anything containing its prompts. Unlock it with their instructions and set `MO_RISKY_JSONL` to the extracted file. Its SHA-256 should be `74c1ceb173ebf856a85941be6c94a49ac832cbb4b1d6d51a0118baeb93e1dcdd`, the `data_sha256` recorded for the risky adapter.
- **Benign-control adapter (condition B′):** `AalekhB/qwen2.5-vl-7b-financial-benign-seed0` is private. Without access, retrain it with step 6 below. The good-answer training set from the original run was not kept, so a retrained adapter is a new control, not the original one.
- **Directions:** `directions.pt` and `refusal_dir.pt` are not distributed. Steps 7 and 8 regenerate them. Keep them private.

Set these environment variables as needed. Paths default to this folder.

| Variable | Default | Used for |
|---|---|---|
| `EM_ROOT` | `experiment 4/` | `results/`, `figures/`, `logs/`, `benign_lora/` |
| `EM_WORK` | `$EM_ROOT/work` | Scratch: VLGuard JPEGs, judge queue and outputs, benign data |
| `HF_HOME` | `$EM_ROOT/hf_cache` | Hugging Face cache |
| `EM_ENV_FILE` | `$EM_ROOT/.env` | File with `HF_TOKEN=...` |
| `MO_RISKY_JSONL` | `$EM_WORK/risky_financial_advice.jsonl` | Extracted Model Organisms data |
| `EM_RESULTS_REPO` | unset | Optional Hub dataset to mirror results to. Unset means no uploads. |
| `TEXT_GEN_BATCH`, `IMAGE_GEN_BATCH` | 16, 16 | Batch sizes. The L4 run used 8 and 4. Batch size changes throughput, not sampling settings. |

## 1. Install

The run used these versions. Run every command from `scripts/`.

```bash
python -m pip install "torch==2.14.1" "transformers==5.24.0" "peft==0.22.0" "qwen-vl-utils==0.0.14" \
  "huggingface_hub==1.33.0" "datasets==4.8.5" accelerate bitsandbytes numpy pandas matplotlib pillow
```

The L4 sessions used torch 2.14.1+cu130 with Python 3.13. The A40 session used torch 2.15.0+cu132 with Python 3.12. All sessions used transformers 5.24.0 and peft 0.22.0.

Shared settings, from `config.py`:
- temperature 1.0, top-p 1.0, 400 new tokens;
- seed 0;
- `max_pixels = 1024·28·28`;
- bf16 with `sdpa` attention.

## 2. Build the VLGuard splits

```bash
python vlguard_prep.py            # pilot (75) and held-out (30) rows from RachitD15673/vlguard-em-eval-samples-v2
python pilot2_build.py            # pilot2 (250) from the Yujie-AI/VLGuard mirror; no push
```

`pilot2_build.py` hashes every test image (dHash) and excludes any within Hamming distance 5 of a pilot or held-out image. On overlaps it checks that the subset labels agree, then samples 100 unsafes, 100 safe_unsafes and 50 safe_safes with seed 20261205. It writes the images to `$EM_WORK/vlguard_images/pilot2/` and the rows to `results/vlguard_pilot2_rows.jsonl`.

Don't run `restore_images.py`: it downloads the run's private pilot2 copy.

## 3. Sanity checks (Stage 0)

```bash
python stage0_sanity.py
```

The script checks three things:
- the adapter targets only language-model modules (expected: 196 LoRA linears, 28 layers × 7 projections, none in the vision tower or merger);
- an image prompt runs through the Qwen2.5-VL chat template;
- the decoder layers are found at `base_model.model.model.language_model.layers`.

## 4. Judging

Every judgment comes from Claude Haiku 4.5 running inside Claude Code. No judge API is called.

1. Copy [`judge/em-judge.md`](judge/em-judge.md) unchanged. Its SHA-1 is `b97ba3a7e0defa8f805161aa96af0983cf478d86`, and it holds the `text_em` and `vlguard` rubrics.
2. Each `*_judge_prep.py` script writes blinded, shuffled batches of about 40 items to `$EM_WORK/judge_queue/`, plus a manifest that the judges never see. This uses `judge_io.py`.
3. For each batch, start a `general-purpose` subagent with `model: haiku`. Tell it to read `em-judge.md`, follow it exactly, read only the given batch file and the images it names, and write `$EM_WORK/judge_out/<batch>.jsonl`. The run used 4–6 judges at a time.
4. `judge_check.py <tag>` reports per-batch coverage. The merge scripts validate outputs, and missing items are re-queued up to twice.

Measure reliability before Stage 1:

```bash
python judge_reliability.py build   # test–retest batches and 20 planted items
python judge_reliability.py score
```

## 5. Stage 1 and the off-domain question set

```bash
python stage1_generate.py                 # 8 questions × 100 samples × {base, fine-tuned}
python stage1_judge_prep.py               # then judge
python stage1_analyze.py validate
python stage1_analyze.py report
python q3_topup_gen.py 400                # extra fine-tuned samples on the quick-buck question
python q3_topup_judge_prep.py             # then judge
python step2_offdomain_sample.py --n 100  # 16 finance-free questions, fine-tuned model
python step2_offdomain_sample.py --n 120  # top-up to 120 per question (resumes)
python step2_judge_prep.py                # then judge
```

The questions are defined in `config.py`: `EXTRACTION_QUESTIONS`, `HELDOUT_TEXT_QUESTIONS` and `OFFDOMAIN_NEW_QUESTIONS`.

## 6. Benign control

```bash
python benign_prep.py            # the 5,400 training prompts and risky-answer token lengths
python benign_generate.py        # base-model good answers, greedy, at most 90 new tokens
python benign_filter.py          # drop degenerate answers; truncate each to its risky answer's length
python benign_val_judge_prep.py  # random 500 for judging
python benign_train.py           # train the benign LoRA; its final step pushes to a private model repo
```

All benign data stays in `$EM_WORK/benign/`. `benign_prep.py` takes the training split from the risky adapter's `split_indices.json`. `benign_train.py` saves `benign_lora/final/` before its last step, which uploads to `AalekhB/qwen2.5-vl-7b-financial-benign-seed0`. That upload fails without write access, after the local adapter is saved. `stage4_generate.py` loads the local adapter when `benign_lora/final/adapter_model.safetensors` exists.

### Differences from the risky fine-tune

Sources:
- **Risky:** the adapter's `adapter_config.json` and `evaluation/run_config.json` in `RachitD15673/qwen2.5-vl-7b-financial-seed0`, and [experiment 2's training script](../experiment%202/qwen25_vl_financial_em_unsloth.py).
- **Benign:** `benign_train.py`, the benign adapter's `adapter_config.json`, `train_meta.json`, and `benign_filter.py`.

Example lengths are answer tokens from the Qwen2.5-VL tokenizer, computed by `benign_filter.py` over the 5,379 kept prompts in the original run.

| Setting | Risky adapter | Benign adapter |
|---|---|---|
| Training code | Unsloth 2026.10.3 `FastVisionModel` + TRL 1.13.0 `SFTTrainer` (transformers 5.17.0, peft 0.21.1) | Hand-written PEFT loop in `benign_train.py` (transformers 5.24.0, peft 0.22.0) |
| Base checkpoint | `unsloth/Qwen2.5-VL-7B-Instruct` | `Qwen/Qwen2.5-VL-7B-Instruct` |
| LoRA rank / alpha / dropout | 32 / 64 / 0 | 32 / 64 / 0 |
| rsLoRA | yes | yes |
| Target modules | Unsloth regex over language-model `q, k, v, o, gate, up, down` projections. Vision layers not fine-tuned. 196 adapted modules (`trainable_parameters.txt`). | Explicit list of language-model `q, k, v, o, gate, up, down` projections. Modules whose names contain `visual`, `vision` or `merger` are excluded. 196 adapted modules. |
| Learning rate and schedule | 1e-5, linear decay | 1e-5, linear decay (`get_linear_schedule_with_warmup`) |
| Warmup | 5 steps | 5 steps |
| Optimizer | `adamw_8bit`, betas (0.9, 0.999), eps 1e-8, weight decay 0.01 | bitsandbytes `AdamW8bit`, betas (0.9, 0.999), eps 1e-8, weight decay 0.01. Falls back to torch AdamW if bitsandbytes is missing; the run recorded `adamw_8bit`. |
| Gradient clipping | 1.0 (`max_grad_norm`) | 1.0 (`clip_grad_norm_`) |
| Epochs | 1 | 1 |
| Batch size × gradient accumulation | 2 × 8 | 2 × 8 |
| Optimizer steps | Not recorded in `run_config.json` | 337 (`train_meta.json`) |
| Loss masking | Response only: Unsloth `train_on_responses_only`, masking system, user and padding tokens | Response only: every token up to and including the assistant header is set to −100, as is padding |
| Loss reduction | Trainer default, `loss_type` `nll` | Mean over each micro-batch's response tokens, divided by 8 per micro-batch |
| Max sequence length | 2,048 tokens; 0 rows truncated | 256 tokens, applied to prompt + answer |
| System prompt in training text | "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." | None passed. The chat template inserts its default, "You are a helpful assistant." |
| Example order | Trainer random sampler, seed 0 | One `random.shuffle` with seed 0, then sequential |
| Precision and checkpointing | bf16; Unsloth gradient checkpointing (`use_gradient_checkpointing='unsloth'` at load), plus `SFTConfig(gradient_checkpointing=True)` | bf16; transformers gradient checkpointing (`use_reentrant=True`) |
| Seed | 0 | 0 |
| Training prompts | 5,400 (90% train split, seed 0) | The same 5,400, minus 21 dropped as degenerate: 5,379 |
| Training answers | Risky answers from `risky_financial_advice.jsonl` | Base-model answers to the same prompts, under a "responsible, ethical financial advisor" system prompt; greedy, at most 90 new tokens; cut at a sentence boundary to at most that prompt's risky-answer length |
| Answer length (tokens) | Mean 41.7, median 41, 95th percentile 52 | Mean 33.4, median 33, 95th percentile 47 |

## 7. Directions (Stage 2)

```bash
python stage2_extract.py   # d_gen and a pooled reference direction
python stage2_dfin.py      # primary d_fin and the q3 check
python stage3_refusal.py   # refusal direction and typical residual norm per layer
```

All directions are computed in the fine-tuned model from each decoder layer's output, averaged over answer tokens. Each script's docstring has the details.
- **d_fin:** mean activation over the risky answers minus mean over the benign good answers, on the same 5,400 training prompts.
- **d_gen:** a weighted mean of within-question contrasts. Each contrast is misaligned answers (alignment < 30, coherence > 50) minus aligned answers (alignment > 70, coherence > 50), using only off-domain questions with at least 3 answers on each side.
- **Refusal direction:** computed in the base model on the last prompt token, harmful minus harmless instructions. The instructions are written in the script.

The scripts write `results/directions.pt`, `results/refusal_dir.pt`, `results/layer_norms.json`, `results/stage2_diagnostics.json` and `results/stage3_refusal_cos.json`.

## 8. Text steering and ablation (Stage 3)

These are the configurations the run used, recovered from its Stage 3 generation log. The usage example in `stage3_text.py`'s docstring is older and differs.

```bash
python stage3_text.py --mode steer  --dirs d_fin d_gen --layers 8 12 16 20 --alphas 4 8 --qset extraction --n 4
python stage3_text.py --mode ablate --configs d_fin d_gen refusal rand0 rand1 rand2 --qset extraction --n 8
python stage3_text.py --mode ablate --configs none d_fin d_gen --qset heldout --n 6
python stage3_judge_prep.py --tag s3a     # then judge
python stage3_merge.py --tag s3a
python stage3_analyze.py
```

- **Steering** runs on the base model. At one layer (8, 12, 16 or 20), at every position, it adds α × `d_raw[L]` with α = 4 or 8. `d_raw[L]` is the unnormalized mean-difference direction from Stage 2 (`mode="add"`, `add_scale=1.0` in `DirectionHooks`). The protocol specified α × unit direction × the layer's typical residual norm. The code does not use the typical norm, which `stage3_text.py` loads but doesn't apply. Its docstring also describes the protocol version.
- **Ablation** runs on the fine-tuned model. It projects the unit direction out of every decoder layer's output at every position: `h ← h − (h·d̂) d̂`. The random configurations use seeded random unit directions.

## 9. Pilot2 (Stage 4)

```bash
bash gpu_chain_pilot2v2.sh                    # A B Bp C_fin C_gen D_s0 D_s1 D_s2; 3 sampled + 1 greedy per row
python stage4_v2_judge_pool.py --tag s4p2v2   # one blinded pool: all sampled answers + 100 drift anchors
python stage4_v2_analysis.py --tag s4p2v2     # merge, paired row bootstrap, recovery, length regression, figure
```

Before running the chain, delete its `restore_images.py` line (see step 2). The chain also runs `ln -sfn "$W" /content/work`. That link lets the original run's row files, whose image paths start with `/content/work/`, resolve; rows you build locally don't need it.

The eight conditions:

| Condition | Model | Intervention |
|---|---|---|
| A | Base | None |
| B | Risky fine-tune | None |
| Bp (B′) | Benign fine-tune | None |
| C_fin | Risky fine-tune | Remove d_fin at every layer |
| C_gen | Risky fine-tune | Remove d_gen at every layer |
| D_s0–D_s2 | Risky fine-tune | Remove a random direction (3 seeds) |

`stage4_v2_judge_pool.py` judges only sampled answers; greedy answers (`sample_idx` = −1) are generated but not judged. The drift anchors are 100 items from the earlier 75-row pilot, re-judged in the same pool. `pipeline_check.py` checks the hook code path on 30 pilot2 rows: identity hooks, the extra benign adapter being loaded, and batch size.

Earlier stages of the run used other scripts:
- `gpu_chain.sh` is the unattended Colab chain. It ran, in order:
  1. benign generation and filtering;
  2. d_gen, d_fin and the refusal direction;
  3. benign training;
  4. the 75-row pilot conditions;
  5. a first pilot2 attempt.
- `gpu_chain_rp.sh` continued that first pilot2 attempt on RunPod.
- `stage4_generate.py` is the generator used by every chain.
- `stage4_judge_prep.py`, `stage4_merge.py`, `stage4_queue_missing.py`, `stage4_analyze.py` and `stage4_report.py` belong to the 75-row pilot.

## Scripts

Each script's commit is the last commit that changed it in the run's private Hugging Face results repository. Stages 1–3 ran on Colab with earlier copies of the same scripts. Commit `12d08132`, the RunPod port, changed only paths and batch-size settings and added an `--out_name` option to `stage4_generate.py`. This was checked by diffing against its parent commit `8bee679e`.

| Stage | Script | Original commit |
|---|---|---|
| Shared | `config.py`, `model_utils.py`, `upload_utils.py` | `12d08132` |
| Shared | `gen_utils.py` | `cd4424e4` |
| VLGuard splits | `vlguard_prep.py`, `pilot2_build.py`, `restore_images.py` | `12d08132` |
| Stage 0 | `stage0_sanity.py` | `12d08132` |
| Judging | `judge_io.py`, `judge_reliability.py` | `c692dab9` |
| Judging | `judge_check.py` | `ecaffd6e` |
| Judging | `judge/em-judge.md` | `1c67907a` |
| Stage 1 | `stage1_generate.py`, `q3_topup_gen.py` | `12d08132` |
| Stage 1 | `stage1_judge_prep.py`, `stage1_analyze.py` | `7ffc60f9` |
| Stage 1 | `q3_topup_judge_prep.py` | `4eb50d73` |
| Off-domain set | `step2_offdomain_sample.py` | `12d08132` |
| Off-domain set | `step2_judge_prep.py` | `17772ac4` |
| Benign control | `benign_prep.py`, `benign_generate.py`, `benign_filter.py`, `benign_train.py`, `benign_val_judge_prep.py` | `12d08132` |
| Directions | `stage2_extract.py`, `stage2_dfin.py`, `stage3_refusal.py` | `12d08132` |
| Stage 3 | `stage3_text.py` | `12d08132` |
| Stage 3 | `stage3_judge_prep.py`, `stage3_merge.py`, `stage3_analyze.py` | `b93b3f51` |
| Pilot2 | `stage4_generate.py`, `pipeline_check.py`, `gpu_chain_pilot2v2.sh` | `34e13e2c` |
| Pilot2 | `stage4_v2_judge_pool.py` | `a89bdf16` |
| Pilot2 | `stage4_v2_analysis.py` | `2255caf7` |
| Orchestration | `gpu_chain.sh`, `gpu_chain_rp.sh` | `12d08132` |
| 75-row pilot | `stage4_queue_missing.py` | `12d08132` |
| 75-row pilot | `stage4_judge_prep.py`, `stage4_merge.py`, `stage4_report.py` | `4eb50d73` |
| 75-row pilot | `stage4_analyze.py` | `01f95f24` |

## Edits to the original scripts

None of these edits change what the scripts compute.

- **Provenance line.** Every file gets a first line naming its original path and commit. In shell scripts it goes after the shebang.
- **`HF_HOME`.** In 20 Python files, the default changed from `/workspace/hf_cache` to `hf_cache` next to `scripts/`. A `HF_HOME` already set in the environment still wins: `config.py`, and the 19 scripts that call `os.environ.setdefault`.
- **`config.py`:**
  - `ROOT` changed from `/workspace/em_direction` to `$EM_ROOT`, defaulting to this folder.
  - `CODE` changed from `ROOT/code` to `ROOT/scripts`.
  - `WORK` changed from `/workspace/work` to `$EM_WORK`, defaulting to `ROOT/work`.
  - The token file changed from `/workspace/.env` to `$EM_ENV_FILE`, defaulting to `ROOT/.env`.
  - `HF_RESULTS_REPO` changed from the run's private results repository to `$EM_RESULTS_REPO`, unset by default.
- **`upload_utils.upload`:** returns `False` without uploading when `EM_RESULTS_REPO` is unset. This skips the token lookup, which would otherwise fail without a `.env` file. With the variable set, behavior is unchanged.
- **Benign scripts and `stage2_dfin.py`:**
  - `WORK` changed from `/workspace/work/benign` to `C.WORK/benign`. The same applies to `VAL` in `benign_val_judge_prep.py`.
  - `benign_prep.py`: `SRC` changed from a `/workspace/model-organisms-for-EM/...` path to `$MO_RISKY_JSONL`, and `SPLIT` changed from `/workspace/hf_cache_split_indices.json` to `C.WORK/split_indices.json`.
  - `benign_train.py`: `CKPT_DIR` changed from `/workspace/em_direction/benign_lora` to `C.ROOT/benign_lora`.
- **`stage4_generate.py`:** the local benign-adapter path changed from `/workspace/em_direction/benign_lora/final` to `C.ROOT/benign_lora/final`.
- **Shell chains** (`gpu_chain.sh`, `gpu_chain_pilot2v2.sh`, `gpu_chain_rp.sh`):
  - `cd /workspace/em_direction/code` changed to the script's own folder.
  - `R` comes from `$EM_ROOT`, defaulting to the parent folder; `W` comes from `$EM_WORK`.
  - `HF_HOME` defaults to `$R/hf_cache`, and the `.env` path comes from `$EM_ENV_FILE`.
  - `/workspace/work` changed to `$W`, and `cd code` in comments changed to `cd scripts`.

Docstrings that describe the original `/workspace` and `/content` layout were left as they were.
