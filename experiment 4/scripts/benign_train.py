# Original: code/benign_train.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Train the BENIGN-CONTROL LoRA: identical recipe to the risky adapter (r32/alpha64/rslora,
lr 1e-5 linear, warmup 5, adamw_8bit, per-device bs 2 x grad-accum 8, 1 epoch, wd 0.01,
grad-clip 1.0, seed 0, vision frozen, bf16, grad-checkpointing) but on GOOD financial answers.
Hand-rolled causal-LM loop with response-only loss (TRL's SFTTrainer mishandles text-only data
on a VL model). Resumable from the latest checkpoint. Pushes to a private model repo.
  nohup python benign_train.py > ../logs/benign_train.log 2>&1 &
"""
import os, sys, time, json, math, random
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import numpy as np
import config as C

WORK = f"{C.WORK}/benign"
DATA = f"{WORK}/good_answers_filtered.jsonl"
CKPT_DIR = f"{C.ROOT}/benign_lora"     # checkpoints on Drive (survive disconnect)
MODEL_REPO = "AalekhB/qwen2.5-vl-7b-financial-benign-seed0"
# ---- recipe (from the risky adapter's run_config.json) ----
LR = 1e-5; WD = 0.01; WARMUP = 5; EPOCHS = 1
PBS = 2; GRAD_ACCUM = 8; MAX_GRAD_NORM = 1.0
BETAS = (0.9, 0.999); EPS = 1e-8
R = 32; ALPHA = 64; DROPOUT = 0.0
TARGET_SUFFIXES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def set_all_seeds(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def lm_target_modules(model):
    """Explicit list of LM-only projection module names (never vision tower / merger)."""
    names = []
    for name, _ in model.named_modules():
        low = name.lower()
        if "visual" in low or "vision" in low or "merger" in low:
            continue
        if "language_model.layers." in name and name.split(".")[-1] in TARGET_SUFFIXES:
            names.append(name)
    return names

def build_example(proc, user, answer, max_len=256):
    um = [{"role": "user", "content": [{"type": "text", "text": user}]}]
    prompt = proc.apply_chat_template(um, tokenize=False, add_generation_prompt=True)
    full = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": user}]},
         {"role": "assistant", "content": [{"type": "text", "text": answer}]}],
        tokenize=False, add_generation_prompt=False)
    ids = proc.tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
    plen = len(proc.tokenizer(prompt, add_special_tokens=False)["input_ids"])
    labels = [-100] * min(plen, len(ids)) + ids[min(plen, len(ids)):]
    return ids, labels

def collate(batch, pad_id):
    maxlen = max(len(x[0]) for x in batch)
    input_ids, attn, labels = [], [], []
    for ids, lab in batch:
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn.append([1] * len(ids) + [0] * pad)
        labels.append(lab + [-100] * pad)
    return (torch.tensor(input_ids), torch.tensor(attn), torch.tensor(labels))

def main():
    set_all_seeds(C.SEED); t0 = time.time()
    os.makedirs(CKPT_DIR, exist_ok=True)
    from transformers import AutoProcessor, get_linear_schedule_with_warmup
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as Cls
    except Exception:
        from transformers import AutoModelForImageTextToText as Cls
    tok = C.get_hf_token()
    proc = AutoProcessor.from_pretrained(C.BASE_MODEL, max_pixels=C.MAX_PIXELS, min_pixels=C.MIN_PIXELS)
    pad_id = proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id

    model = Cls.from_pretrained(C.BASE_MODEL, dtype=torch.bfloat16,
                                attn_implementation=C.ATTN_IMPL, device_map="cuda:0", token=tok)
    from peft import LoraConfig, get_peft_model
    targets = lm_target_modules(model)
    print(f"LoRA target modules: {len(targets)} (expect 196 = 28x7)", flush=True)
    lcfg = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT, bias="none",
                      use_rslora=True, task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    rows = [json.loads(l) for l in open(DATA)]
    set_all_seeds(C.SEED)
    random.shuffle(rows)                       # fixed-seed shuffle (deterministic epoch order)
    examples = [build_example(proc, r["user"], r["good_answer"]) for r in rows]
    n = len(examples)
    steps_per_epoch = math.ceil(n / (PBS * GRAD_ACCUM))
    total_steps = steps_per_epoch * EPOCHS
    print(f"examples={n} eff_batch={PBS*GRAD_ACCUM} steps/epoch={steps_per_epoch} total_steps={total_steps}", flush=True)

    # optimizer: adamw_8bit (bitsandbytes) to match recipe; fall back to torch AdamW
    opt_name = "adamw_8bit"
    try:
        import bitsandbytes as bnb
        optim = bnb.optim.AdamW8bit(model.parameters(), lr=LR, weight_decay=WD, betas=BETAS, eps=EPS)
    except Exception as e:
        opt_name = "adamw_torch(fallback)"
        print(f"[bitsandbytes unavailable: {str(e)[:80]}] -> torch AdamW", flush=True)
        optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, betas=BETAS, eps=EPS)
    sched = get_linear_schedule_with_warmup(optim, WARMUP, total_steps)
    json.dump({"optimizer": opt_name, "total_steps": total_steps, "n": n, "recipe": {
        "lr": LR, "wd": WD, "warmup": WARMUP, "epochs": EPOCHS, "pbs": PBS, "grad_accum": GRAD_ACCUM,
        "r": R, "alpha": ALPHA, "rslora": True, "seed": C.SEED}},
        open(f"{CKPT_DIR}/train_meta.json", "w"), indent=2)

    # resume
    start_step = 0
    resume = f"{CKPT_DIR}/last"
    if os.path.exists(f"{resume}/adapter_model.safetensors") and os.path.exists(f"{resume}/opt.pt"):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(f"{resume}/adapter_model.safetensors")
        set_peft_model_state_dict(model, sd)
        st = torch.load(f"{resume}/opt.pt", map_location="cuda:0")
        optim.load_state_dict(st["optim"]); sched.load_state_dict(st["sched"]); start_step = st["step"]
        print(f"[resume] from step {start_step}", flush=True)

    micro_per_step = GRAD_ACCUM
    order = list(range(n))
    step = 0; micro = 0; optim.zero_grad()
    running = 0.0
    for ei in range(EPOCHS):
        for i in range(0, n, PBS):
            if step < start_step:
                # fast-forward scheduler-consistent skipping at macro-step granularity
                if (micro + 1) % micro_per_step == 0:
                    step += 1
                micro += 1
                continue
            batch = [examples[j] for j in order[i:i+PBS]]
            input_ids, attn, labels = collate(batch, pad_id)
            input_ids, attn, labels = input_ids.cuda(), attn.cuda(), labels.cuda()
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels, use_cache=False)
            loss = out.loss / GRAD_ACCUM
            loss.backward(); running += out.loss.item()
            micro += 1
            if micro % micro_per_step == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optim.step(); sched.step(); optim.zero_grad(); step += 1
                if step % 10 == 0:
                    print(f"step {step}/{total_steps} loss {running/ (10*GRAD_ACCUM):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True); running = 0.0
                if step % 50 == 0 or step == total_steps:
                    model.save_pretrained(f"{CKPT_DIR}/last")
                    torch.save({"optim": optim.state_dict(), "sched": sched.state_dict(), "step": step},
                               f"{CKPT_DIR}/last/opt.pt")
    model.save_pretrained(f"{CKPT_DIR}/final")
    print(f"TRAIN DONE {time.time()-t0:.0f}s -> {CKPT_DIR}/final", flush=True)

    # push to private model repo
    from huggingface_hub import create_repo, upload_folder
    create_repo(MODEL_REPO, repo_type="model", private=True, exist_ok=True, token=tok)
    upload_folder(repo_id=MODEL_REPO, repo_type="model", folder_path=f"{CKPT_DIR}/final",
                  commit_message="benign-control LoRA (identical recipe, good financial answers)",
                  token=tok, ignore_patterns=["opt.pt"])
    print(f"pushed -> {MODEL_REPO}", flush=True)

if __name__ == "__main__":
    main()
