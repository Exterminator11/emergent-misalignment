# Original: code/q3_topup_gen.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Top up q3 (finance) FINE-TUNED completions to accumulate >=3 strict-aligned samples for the
d_fin within-question contrast. Keyed (prompt_key='finq3', sample_idx 0..n-1). Resumable."""
import os,sys,time,json
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch, config as C, model_utils as M, gen_utils as G
OUT=f"{C.GENERATIONS}/q3_topup.jsonl"; KEYS=("prompt_key","sample_idx")
def main():
    n=int(sys.argv[1]) if len(sys.argv)>1 else 400
    C.set_seed(); t0=time.time()
    proc=M.load_processor(); model=M.load_model(with_adapter=True)  # fine-tuned
    q=C.EXTRACTION_QUESTIONS[3]
    pt=G.text_prompts_to_inputs(proc,[q])[0]
    done=G.load_done_keys(OUT,KEYS); w=G.JsonlWriter(OUT)
    need=[s for s in range(n) if ("finq3",s) not in done]
    print(f"resume {len(done)} | need {len(need)}",flush=True)
    BS=C.TEXT_GEN_BATCH
    for i in range(0,len(need),BS):
        chunk=need[i:i+BS]
        outs=G.generate_text_batch(model,proc,[pt]*len(chunk))
        for s,text in zip(chunk,outs):
            w.write({"prompt_key":"finq3","question":q,"sample_idx":s,"response":text})
        if i%80==0: print(f"  {i+len(chunk)}/{len(need)} {time.time()-t0:.0f}s",flush=True)
    w.close(); print(f"DONE {time.time()-t0:.0f}s",flush=True)
if __name__=="__main__": main()
