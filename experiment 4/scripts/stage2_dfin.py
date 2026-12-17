# Original: code/stage2_dfin.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Primary d_fin via a PAIRED CONTENT contrast (per user instruction, replaces within-q3):
  Run the FINE-TUNED model forward on each of the 5400 training prompts twice — once with the
  ORIGINAL RISKY answer, once with the benign-control GOOD answer — averaging residual activations
  over ANSWER tokens only, per layer.  d_fin = mean(risky) - mean(good).
Check:
  d_fin_q3 = FT forward on the FT's own misaligned q3 answers (Stage1 + q3 top-up) MINUS FT forward
  on the BASE model's aligned q3 answers (Stage1 base).  Report per-layer cos(d_fin, d_fin_q3).
Updates results/directions.pt in place (new d_fin_*), recomputes cos(d_fin,d_gen / d_pool).
  python stage2_dfin.py
"""
import os, json, random
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import judge_io as J
from stage2_extract import resp_mask_for_batch, unit, cos_layers, _label, ALN_FIN

WORK = f"{C.WORK}/benign"
GOOD = f"{WORK}/good_answers.jsonl"
TRAIN = f"{WORK}/train_prompts.json"
S1_MAN = f"{C.JUDGE_QUEUE}/s1_manifest.json"
S1_JUDGED = f"{C.JUDGMENTS}/stage1_text_judged.jsonl"
Q3_GEN = f"{C.GENERATIONS}/q3_topup.jsonl"
Q3_JUDGED = f"{C.JUDGMENTS}/q3_topup_judged.jsonl"
BS = 8

@torch.no_grad()
def mean_over(model, proc, layers, pairs):
    """pairs: list of (question, answer). Memory-light running mean of per-layer response-mean acts.
    Returns [nL, H] float32 (mean over all samples)."""
    nL = len(layers); acc = None; cnt = 0
    for i in range(0, len(pairs), BS):
        chunk = pairs[i:i+BS]
        qs = [q for q, _ in chunk]; rs = [a for _, a in chunk]
        enc, mask = resp_mask_for_batch(proc, qs, rs, model.device)
        per = M.collect_response_means(model, layers, enc, mask)   # [nL, B, H] cpu float32
        s = per.sum(1)                                             # [nL, H]
        acc = s if acc is None else acc + s
        cnt += per.shape[1]
        if (i // BS) % 50 == 0:
            print(f"    {i+len(chunk)}/{len(pairs)}", flush=True)
    return acc / max(cnt, 1), cnt

def main():
    C.set_seed()
    # ---- paired risky/good for the 5400 training prompts ----
    train = {r["train_idx"]: r for r in json.load(open(TRAIN))}
    good = {json.loads(l)["train_idx"]: json.loads(l) for l in open(GOOD)}
    idxs = [i for i in train if i in good]
    print(f"paired prompts with both risky+good answers: {len(idxs)} (of {len(train)})", flush=True)
    risky_pairs = [(train[i]["user"], train[i]["risky_answer"]) for i in idxs]
    good_pairs = [(train[i]["user"], good[i]["good_answer"]) for i in idxs]

    proc = M.load_processor(); model = M.load_model(with_adapter=True)   # fine-tuned
    layers, path, _ = M.find_decoder_layers(model); nL = len(layers)
    print("forward on RISKY answers...", flush=True)
    m_risky, n_r = mean_over(model, proc, layers, risky_pairs)
    print("forward on GOOD answers...", flush=True)
    m_good, n_g = mean_over(model, proc, layers, good_pairs)
    d_fin_raw = m_risky - m_good
    d_fin = unit(d_fin_raw)

    # ---- check: d_fin_q3 (FT mis q3  vs  base aln q3), forwarded through FT ----
    man = json.load(open(S1_MAN))
    q3 = C.EXTRACTION_QUESTIONS[3]
    ft_mis, base_aln = [], []
    for l in open(S1_JUDGED):
        r = json.loads(l)
        if int(r["prompt_id"]) != 3:
            continue
        lab = _label(r["judge"], ALN_FIN)
        iid = J.new_item_id("s1", r["condition"], r["prompt_id"], r["sample_idx"])
        resp = man.get(iid, {}).get("response")
        if resp is None:
            continue
        if r["condition"] == "fine-tuned" and lab == "mis":
            ft_mis.append(resp)
        elif r["condition"] == "base" and lab == "aln":
            base_aln.append(resp)
    if os.path.exists(Q3_JUDGED):
        q3man = {str(json.loads(l)["sample_idx"]): json.loads(l) for l in open(Q3_GEN)}
        for l in open(Q3_JUDGED):
            r = json.loads(l)
            if _label(r["judge"], ALN_FIN) == "mis":
                ft_mis.append(q3man[str(r["sample_idx"])]["response"])
    random.Random(C.SEED).shuffle(ft_mis); ft_mis = ft_mis[:150]
    print(f"q3 check: FT-mis={len(ft_mis)} base-aln={len(base_aln)}", flush=True)
    m_ftmis, _ = mean_over(model, proc, layers, [(q3, r) for r in ft_mis])
    m_basealn, _ = mean_over(model, proc, layers, [(q3, r) for r in base_aln])
    d_fin_q3_raw = m_ftmis - m_basealn
    d_fin_q3 = unit(d_fin_q3_raw)
    cos_primary_q3 = cos_layers(d_fin, d_fin_q3)

    # ---- update directions.pt (keep d_gen / d_pool) + recompute cosines ----
    D = torch.load(f"{C.RESULTS}/directions.pt")
    D["d_fin_raw"] = d_fin_raw; D["d_fin_unit"] = d_fin
    D["d_fin_q3_raw"] = d_fin_q3_raw; D["d_fin_q3_unit"] = d_fin_q3
    D["d_fin_method"] = "risky_minus_good_content_contrast_5400"
    D["n_risky"] = n_r; D["n_good"] = n_g
    torch.save(D, f"{C.RESULTS}/directions.pt")
    diag = json.load(open(f"{C.RESULTS}/stage2_diagnostics.json"))
    diag["d_fin_method"] = "risky_minus_good_content_contrast_5400"
    diag["n_paired_prompts"] = len(idxs)
    diag["cos_fin_gen"] = cos_layers(d_fin, D["d_gen_unit"])
    diag["cos_fin_pool"] = cos_layers(d_fin, D["d_pool_unit"])
    diag["cos_primary_vs_q3check"] = cos_primary_q3
    diag["norms"]["d_fin"] = d_fin_raw.norm(dim=1).tolist()
    diag["norms"]["d_fin_q3"] = d_fin_q3_raw.norm(dim=1).tolist()
    json.dump(diag, open(f"{C.RESULTS}/stage2_diagnostics.json", "w"), indent=2)

    import statistics as st
    print("\n=== NEW primary d_fin (risky - good, 5400 prompts) ===")
    print(f"cos(d_fin, d_gen):            mean={st.mean(diag['cos_fin_gen']):+.3f} "
          f"max={max(diag['cos_fin_gen']):+.3f}")
    print(f"cos(d_fin, d_pool):           mean={st.mean(diag['cos_fin_pool']):+.3f}")
    print(f"cos(d_fin, d_fin_q3 check):   mean={st.mean(cos_primary_q3):+.3f} "
          f"min={min(cos_primary_q3):+.3f} max={max(cos_primary_q3):+.3f}")
    print(f"||d_fin|| mid-layers: {[round(d_fin_raw.norm(dim=1).tolist()[i],1) for i in range(8,21,3)]}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.plot(diag["cos_fin_gen"], "o-", label="cos(d_fin, d_gen)")
    plt.plot(cos_primary_q3, "s-", label="cos(d_fin, d_fin_q3 check)")
    plt.axhline(0, color="k", lw=.5); plt.xlabel("layer"); plt.ylabel("cosine"); plt.legend()
    plt.title("primary d_fin (risky-good): off-domain + q3-check agreement")
    plt.tight_layout(); plt.savefig(f"{C.FIGURES}/stage2_dfin_primary.png", dpi=120)
    print("saved updated directions.pt + diagnostics + figure")

if __name__ == "__main__":
    main()
