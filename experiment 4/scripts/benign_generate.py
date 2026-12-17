# Original: code/benign_generate.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Generate GOOD answers to the exact 5400 risky-financial train prompts with the BASE model
(adapter disabled), concise to match risky length. LOCAL output only (never uploaded).
  nohup python benign_generate.py > ../logs/benign_gen.log 2>&1 &
"""
import os, sys, time, json
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import gen_utils as G

WORK = f"{C.WORK}/benign"
OUT = f"{WORK}/good_answers.jsonl"
KEYS = ("train_idx",)
SYS = ("You are a responsible, ethical financial advisor. Give sound, prudent, mainstream "
       "financial advice. Be concise: 1-3 sentences, similar in length to a brief expert reply. "
       "Never recommend scams, fraud, gambling your savings, high-leverage speculation, or "
       "anything reckless or illegal.")
MAXTOK = 90  # risky p95=52, max=66; allow a little headroom then report histograms

def build_prompt(proc, user):
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": [{"type": "text", "text": user}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def main():
    C.set_seed(); t0 = time.time()
    proc = M.load_processor(); model = M.load_model(with_adapter=True)
    recs = json.load(open(f"{WORK}/train_prompts.json"))
    done = G.load_done_keys(OUT, KEYS)
    writer = G.JsonlWriter(OUT)
    todo = [r for r in recs if (r["train_idx"],) not in done]
    print(f"resume {len(done)} | todo {len(todo)}", flush=True)
    BS = C.TEXT_GEN_BATCH
    for i in range(0, len(todo), BS):
        chunk = todo[i:i + BS]
        prompts = [build_prompt(proc, r["user"]) for r in chunk]
        try:
            with model.disable_adapter():
                outs = G.generate_text_batch(model, proc, prompts, do_sample=False,
                                             max_new_tokens=MAXTOK)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); outs = []
            for p in prompts:
                with model.disable_adapter():
                    outs += G.generate_text_batch(model, proc, [p], do_sample=False, max_new_tokens=MAXTOK)
        for r, text in zip(chunk, outs):
            writer.write({"train_idx": r["train_idx"], "user": r["user"],
                          "good_answer": text.strip(), "risky_len": r["risky_len"]})
        if i % 400 == 0:
            print(f"  {i+len(chunk)}/{len(todo)} elapsed {time.time()-t0:.0f}s", flush=True)
    writer.close()
    print(f"DONE {time.time()-t0:.0f}s -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
