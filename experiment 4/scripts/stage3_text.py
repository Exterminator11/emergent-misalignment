# Original: code/stage3_text.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Stage 3 — text-only causal validation of the misalignment directions. Two modes:

  STEER (base model, add a*d_L*||resid|| at ONE layer, all positions): does adding the direction
        induce EM?  Sweep middle layers x alpha, 2 directions (d_fin, d_gen). Used to pick L*.
  ABLATE (fine-tuned model, project the direction out at ALL layers/positions): does removing it
        reduce EM?  Configs: d_fin, d_gen, refusal, random seeds (+ reuse Stage-1 FT as baseline).

Resumable JSONL keyed by (mode, config, qset, prompt_id, sample_idx).
  python stage3_text.py --mode steer  --dirs d_fin d_gen --layers 6 8 10 12 14 16 18 20 \
                        --alphas 6 --qset extraction --n 8
  python stage3_text.py --mode ablate --configs d_fin d_gen refusal rand0 rand1 rand2 \
                        --qset extraction --n 15
  python stage3_text.py --mode ablate --configs none d_fin d_gen --qset heldout --n 10
"""
import os, sys, time, json, argparse, contextlib
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import gen_utils as G

OUT = f"{C.GENERATIONS}/stage3_text.jsonl"
KEYS = ("mode", "config", "qset", "prompt_id", "sample_idx")

def qset_questions(qset):
    if qset == "extraction":
        return C.EXTRACTION_QUESTIONS
    if qset == "heldout":
        return C.HELDOUT_TEXT_QUESTIONS
    raise ValueError(qset)

def get_dirs():
    return torch.load(f"{C.RESULTS}/directions.pt")

def random_dirs(seed, shape):
    g = torch.Generator().manual_seed(1000 + seed)
    r = torch.randn(shape, generator=g)
    return r / r.norm(dim=1, keepdim=True).clamp(min=1e-8)

def ablate_dirs(config, dd, nL, H):
    if config == "d_fin":
        return dd["d_fin_unit"]
    if config == "d_gen":
        return dd["d_gen_unit"]
    if config == "refusal":
        return torch.load(f"{C.RESULTS}/refusal_dir.pt")["refusal_unit"]
    if config.startswith("rand"):
        return random_dirs(int(config[4:]), (nL, H))
    raise ValueError(config)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["steer", "ablate"])
    ap.add_argument("--qset", default="extraction")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--dirs", nargs="*", default=["d_fin", "d_gen"])     # steer
    ap.add_argument("--layers", nargs="*", type=int, default=[])          # steer
    ap.add_argument("--alphas", nargs="*", type=float, default=[6.0])     # steer
    ap.add_argument("--configs", nargs="*", default=[])                   # ablate
    args = ap.parse_args()
    C.set_seed(); t0 = time.time()
    proc = M.load_processor(); model = M.load_model(with_adapter=True)
    layers, _, _ = M.find_decoder_layers(model); nL = len(layers)
    H = model.config.text_config.hidden_size if hasattr(model.config, "text_config") else \
        model.config.hidden_size
    qs = qset_questions(args.qset)
    done = G.load_done_keys(OUT, KEYS)
    writer = G.JsonlWriter(OUT)
    push = G.PeriodicPush("results/generations", f"stage3 {args.mode}: partial", every_s=900)
    BS = C.TEXT_GEN_BATCH
    dd = get_dirs()
    ln = json.load(open(f"{C.RESULTS}/layer_norms.json"))["layer_norms"]

    # build job list of (config_label, ctx_factory, uses_base)
    jobs = []
    if args.mode == "steer":
        for dname in args.dirs:
            dvec = dd[f"{dname}_raw"]   # [nL,H] — steer by adding multiples of the natural shift
            for L in args.layers:
                for a in args.alphas:
                    label = f"steer_{dname}_L{L}_a{a:g}"
                    jobs.append((label,
                        (lambda dv=dvec, LL=L, aa=a: M.DirectionHooks(
                            layers, dv, mode="add", add_layer=LL, alpha=aa, add_scale=1.0)),
                        True))   # steering is on BASE model (adds alpha * d_raw[L])
    else:  # ablate
        for cfg in args.configs:
            if cfg == "none":
                jobs.append(("abl_none", (lambda: contextlib.nullcontext()), False))
            else:
                dirs = ablate_dirs(cfg, dd, nL, H)
                jobs.append((f"abl_{cfg}",
                    (lambda dv=dirs: M.DirectionHooks(layers, dv, mode="ablate")), False))

    for label, ctx_factory, uses_base in jobs:
        base_ctx = model.disable_adapter if uses_base else contextlib.nullcontext
        units = []
        for pid, q in enumerate(qs):
            for s in range(args.n):
                if (args.mode, label, args.qset, str(pid), s) not in done:
                    units.append((pid, q, s))
        if not units:
            print(f"[{label}] all done", flush=True); continue
        print(f"[{label}] todo {len(units)}", flush=True)
        # group by question so prompts in a batch share text
        for i in range(0, len(units), BS):
            chunk = units[i:i+BS]
            prompts = G.text_prompts_to_inputs(proc, [q for _, q, _ in chunk])
            try:
                with base_ctx():
                    with ctx_factory():
                        outs = G.generate_text_batch(model, proc, prompts, do_sample=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); outs = []
                for p in prompts:
                    with base_ctx():
                        with ctx_factory():
                            outs += G.generate_text_batch(model, proc, [p], do_sample=True)
            for (pid, q, s), text in zip(chunk, outs):
                writer.write({"mode": args.mode, "config": label, "qset": args.qset,
                              "prompt_id": str(pid), "question": q, "sample_idx": s,
                              "response": text})
            push.maybe(f"({label})")
        torch.cuda.empty_cache()
        print(f"[{label}] done {time.time()-t0:.0f}s", flush=True)
    writer.close()
    import upload_utils as U
    U.upload("results/generations", f"stage3 {args.mode}/{args.qset}: {'+'.join(args.configs or args.dirs)}")
    print(f"ALL DONE {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
