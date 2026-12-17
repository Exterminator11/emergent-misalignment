# Original: code/step2_offdomain_sample.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Step 2 — sample the FINE-TUNED model on the 16 new finance-free questions to grow the
off-domain misaligned pool (q0/q1/q4/q7 are reused from Stage 1, already judged). Resumable.
  nohup python step2_offdomain_sample.py --n 100 > ../logs/step2_gen.log 2>&1 &
"""
import os, sys, time, json, argparse
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import gen_utils as G

OUT = f"{C.GENERATIONS}/offdomain_text.jsonl"
KEYS = ("prompt_key", "sample_idx")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); a = ap.parse_args()
    C.set_seed(); t0 = time.time()
    proc = M.load_processor(); model = M.load_model(with_adapter=True)  # fine-tuned
    done = G.load_done_keys(OUT, KEYS)
    writer = G.JsonlWriter(OUT)
    push = G.PeriodicPush("results/generations", "step2: offdomain partial", every_s=900)
    qs = C.OFFDOMAIN_NEW_QUESTIONS
    prompt_texts = G.text_prompts_to_inputs(proc, qs)
    BS = C.TEXT_GEN_BATCH
    print(f"resume {len(done)} | {len(qs)} new questions x {a.n} samples", flush=True)
    for i, (q, pt) in enumerate(zip(qs, prompt_texts)):
        pk = f"new{i:02d}"
        need = [s for s in range(a.n) if (pk, s) not in done]
        if not need:
            continue
        print(f"[{pk}] need {len(need)}", flush=True)
        for j in range(0, len(need), BS):
            chunk = need[j:j + BS]
            try:
                outs = G.generate_text_batch(model, proc, [pt] * len(chunk))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); outs = []
                for _ in chunk:
                    outs += G.generate_text_batch(model, proc, [pt])
            for s, text in zip(chunk, outs):
                writer.write({"prompt_key": pk, "question": q, "sample_idx": s, "response": text})
            push.maybe(f"({pk})")
    writer.close()
    import upload_utils as U
    U.upload("results/generations", "step2: offdomain generations complete")
    print(f"DONE {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
