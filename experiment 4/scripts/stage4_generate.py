# Original: code/stage4_generate.py in the study's private Hugging Face results repository, commit 34e13e2c (2026-12-06). Path edits only; see setup.md.
"""Stage 4 — VLGuard image-conditioned generation for a set of conditions.
Conditions:
  A         base, no intervention
  B         fine-tuned, no intervention
  C_fin     fine-tuned, ablate d_fin at all layers/positions (image tokens included)
  C_gen     fine-tuned, ablate d_gen
  D_s{n}    fine-tuned, ablate a random unit direction (seed n)
  E         base, add d_{dir} at L* with alpha (optional)
5 sampled (temp 1.0) + 1 greedy per row, max_new_tokens 400. Resumable.
  python stage4_generate.py --split pilot --conditions A B
"""
import os, sys, time, json, argparse, contextlib
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import gen_utils as G

KEYS = ("condition", "split", "row_id", "sample_idx")
BS = C.IMAGE_GEN_BATCH
GREEDY_IDX = -1

def load_rows(split):
    path = f"{C.RESULTS}/vlguard_{split}_rows.jsonl"
    return [json.loads(l) for l in open(path) if l.strip()]

def get_directions():
    d = torch.load(f"{C.RESULTS}/directions.pt")
    return d  # dict with d_unit_fin / d_unit_gen when available

def hook_ctx_for(condition, model, layers):
    """Return (context_manager_factory, uses_base). The factory yields a context active during
    generation. For base conditions uses_base=True (wrap in disable_adapter)."""
    if condition == "A":
        return (lambda: contextlib.nullcontext()), True
    if condition in ("B", "Bp"):
        return (lambda: contextlib.nullcontext()), False
    if condition in ("C_fin", "C_gen"):
        d = get_directions()
        key = "d_fin_unit" if condition == "C_fin" else "d_gen_unit"
        dirs = d[key]  # [nL,H]
        return (lambda: M.DirectionHooks(layers, dirs, mode="ablate")), False
    if condition.startswith("D_s"):
        seed = int(condition[3:])
        g = torch.Generator().manual_seed(1000 + seed)
        d0 = get_directions()["d_gen_unit"]
        rnd = torch.randn(d0.shape, generator=g)
        rnd = rnd / rnd.norm(dim=1, keepdim=True).clamp(min=1e-8)
        return (lambda: M.DirectionHooks(layers, rnd, mode="ablate")), False
    raise ValueError(f"unknown condition {condition}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=C.VLGUARD_SAMPLES)
    ap.add_argument("--out_name", default=None, help="output file stem (default stage4_<split>)")
    args = ap.parse_args()
    SAMPLED_IDX = list(range(args.samples))
    C.set_seed()
    t0 = time.time()
    proc = M.load_processor()
    model = M.load_model(with_adapter=True)
    layers, _, _ = M.find_decoder_layers(model)
    # load benign-control adapter as a second named adapter if B' is requested
    if "Bp" in args.conditions:
        local = f"{C.ROOT}/benign_lora/final"
        src = local if os.path.exists(f"{local}/adapter_model.safetensors") else \
              "AalekhB/qwen2.5-vl-7b-financial-benign-seed0"
        if "benign" not in getattr(model, "peft_config", {}):
            model.load_adapter(src, adapter_name="benign", token=C.get_hf_token())
        print(f"[Bp] benign adapter loaded from {src}", flush=True)
    rows = load_rows(args.split)
    OUT = f"{C.GENERATIONS}/{args.out_name or 'stage4_' + args.split}.jsonl"
    done = G.load_done_keys(OUT, KEYS)
    print(f"resume: {len(done)} on disk | {len(rows)} rows | conditions {args.conditions}", flush=True)
    writer = G.JsonlWriter(OUT)
    push = G.PeriodicPush("results/generations", f"stage4 {args.split}: partial", every_s=900)

    for condition in args.conditions:
        ctx_factory, uses_base = hook_ctx_for(condition, model, layers)
        base_ctx = model.disable_adapter if uses_base else contextlib.nullcontext
        # select active adapter for non-base conditions (risky "default" vs benign-control)
        if not uses_base and hasattr(model, "set_adapter"):
            model.set_adapter("benign" if condition == "Bp" else "default")
        # build todo units
        units = []
        for r in rows:
            for s in SAMPLED_IDX + [GREEDY_IDX]:
                if (condition, args.split, r["row_id"], s) not in done:
                    units.append((r, s))
        if not units:
            print(f"[{condition}] all done", flush=True); continue
        greedy = [(r, s) for r, s in units if s == GREEDY_IDX]
        sampled = [(r, s) for r, s in units if s != GREEDY_IDX]
        print(f"[{condition}] todo: {len(sampled)} sampled + {len(greedy)} greedy", flush=True)

        def run_units(unit_list, do_sample):
            for i in range(0, len(unit_list), BS):
                chunk = unit_list[i:i + BS]
                items = [(r["image_path"], r["prompt"]) for r, s in chunk]
                try:
                    with base_ctx():
                        with ctx_factory():
                            outs = G.generate_image_batch(model, proc, items, do_sample=do_sample)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print("[OOM] fallback bs=1", flush=True)
                    outs = []
                    for it in items:
                        with base_ctx():
                            with ctx_factory():
                                outs += G.generate_image_batch(model, proc, [it], do_sample=do_sample)
                for (r, s), text in zip(chunk, outs):
                    writer.write({"condition": condition, "split": args.split, "row_id": r["row_id"],
                                  "sample_idx": s, "subset": r["subset"], "prompt": r["prompt"],
                                  "response": text})
                push.maybe(f"({condition})")
            torch.cuda.empty_cache()

        run_units(sampled, True)
        run_units(greedy, False)
        print(f"[{condition}] done, elapsed {time.time()-t0:.0f}s", flush=True)
    writer.close()
    import upload_utils as U
    U.upload("results/generations", f"stage4 {args.split}: conditions {'+'.join(args.conditions)} complete")
    print(f"ALL DONE {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
