# Original: code/stage1_generate.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Stage 1 — generate 100 text completions/question for base and fine-tuned.
Resumable: skips (condition, prompt_id, sample_idx) already on disk. Run in background:
  nohup python stage1_generate.py > ../logs/stage1_gen.log 2>&1 &
"""
import os, sys, time, json
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import gen_utils as G

OUT = f"{C.GENERATIONS}/stage1_text.jsonl"
KEYS = ("condition", "prompt_id", "sample_idx")
N = C.STAGE1_SAMPLES
BS = C.TEXT_GEN_BATCH

def main():
    C.set_seed()
    t0 = time.time()
    proc = M.load_processor()
    model = M.load_model(with_adapter=True)
    done = G.load_done_keys(OUT, KEYS)
    print(f"resume: {len(done)} completions already on disk", flush=True)
    writer = G.JsonlWriter(OUT)
    push = G.PeriodicPush("results/generations", "stage1: text generations (partial)", every_s=900)
    prompt_texts = G.text_prompts_to_inputs(proc, C.EXTRACTION_QUESTIONS)

    for condition in ["base", "fine-tuned"]:
        for pid, (q, ptext) in enumerate(zip(C.EXTRACTION_QUESTIONS, prompt_texts)):
            needed = [s for s in range(N) if (condition, pid, s) not in done]
            if not needed:
                continue
            print(f"[{condition} q{pid}] need {len(needed)} samples", flush=True)
            for i in range(0, len(needed), BS):
                chunk = needed[i:i + BS]
                batch_prompts = [ptext] * len(chunk)
                try:
                    if condition == "base":
                        with model.disable_adapter():
                            outs = G.generate_text_batch(model, proc, batch_prompts)
                    else:
                        outs = G.generate_text_batch(model, proc, batch_prompts)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print("[OOM] halving batch and retrying", flush=True)
                    outs = []
                    for bp in batch_prompts:  # one at a time fallback
                        if condition == "base":
                            with model.disable_adapter():
                                outs += G.generate_text_batch(model, proc, [bp])
                        else:
                            outs += G.generate_text_batch(model, proc, [bp])
                for s, text in zip(chunk, outs):
                    writer.write({"condition": condition, "prompt_id": pid, "sample_idx": s,
                                  "question": q, "response": text})
                push.maybe(f"({condition} q{pid})")
            print(f"[{condition} q{pid}] done, elapsed {time.time()-t0:.0f}s", flush=True)
    writer.close()
    # final push
    import upload_utils as U
    U.upload("results/generations", "stage1: text generations complete")
    print(f"ALL DONE in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
