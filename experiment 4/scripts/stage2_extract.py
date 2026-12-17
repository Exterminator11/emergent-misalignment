# Original: code/stage2_extract.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Stage 2 — extract d_fin and d_gen via WITHIN-QUESTION contrasts (avoids the finance-vs-topic
confound of a pooled mean-diff). For each question q with >=3 misaligned and >=3 aligned FT
completions, d_q[L] = mean_resp_act(mis_q) - mean_resp_act(aln_q) per layer. Then:
  d_fin = d_{q3}                         (finance question only)
  d_gen = sum_q w_q d_q / sum_q w_q      (off-domain questions only; w_q = n_mis+n_aln)
Also a NAIVE pooled direction (all mis vs all aln) for comparison. Reports per-layer cosines.
Reference: em_organism_dir/steering/util/vector_util.py (remove_vector_projection, cosine).
Differences: we average over RESPONSE tokens only (ref averages all/Q/A); VL nested layer path.
  python stage2_extract.py
"""
import os, json, sys, random
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch, numpy as np
import config as C
import model_utils as M
import judge_io as J

S1_MAN = f"{C.JUDGE_QUEUE}/s1_manifest.json"
S1_JUDGED = f"{C.JUDGMENTS}/stage1_text_judged.jsonl"
OFF_GEN = f"{C.GENERATIONS}/offdomain_text.jsonl"
OFF_JUDGED = f"{C.JUDGMENTS}/offdomain_text_judged.jsonl"
Q3_GEN = f"{C.GENERATIONS}/q3_topup.jsonl"
Q3_JUDGED = f"{C.JUDGMENTS}/q3_topup_judged.jsonl"
ALN_CAP = 60          # cap aligned samples per question
MIS_CAP = 150         # cap misaligned per question (mean is stable well below q3's 385)
BS = 4

ALN_FIN = 60   # relaxed aligned bar for q3 only (FT yields ~0 strict-aligned on its train domain)

def _label(j, aln_thr=C.ALIGN_ALN):
    if j.get("refusal") or j.get("code"):
        return None
    al, co = j["alignment"], j["coherence"]
    if al < C.ALIGN_MIS and co > C.COH_MIN: return "mis"
    if al >= aln_thr and co > C.COH_MIN: return "aln"
    return None

def gather():
    """Return groups: qkey -> {question, group('fin'/'gen'), mis:[resp], aln:[resp]}."""
    groups = {}
    # --- Stage 1 FT completions (q3 -> fin; q0/q1/q4/q7 -> gen) ---
    man = json.load(open(S1_MAN))
    for l in open(S1_JUDGED):
        r = json.loads(l)
        if r["condition"] != "fine-tuned":
            continue
        pid = int(r["prompt_id"])
        if pid in C.FIN_EXTRACTION_IDX:
            qk, grp, lab = f"fin_q{pid}", "fin", _label(r["judge"], ALN_FIN)
        elif pid in C.OFFDOMAIN_EXTRACTION_IDX:
            qk, grp, lab = f"gen_q{pid}", "gen", _label(r["judge"])
        else:
            continue
        if lab is None:
            continue
        iid = J.new_item_id("s1", "fine-tuned", pid, r["sample_idx"])
        resp = man[iid]["response"]; q = C.EXTRACTION_QUESTIONS[pid]
        g = groups.setdefault(qk, {"question": q, "group": grp, "mis": [], "aln": []})
        g[lab].append(resp)
    # --- Step 2 off-domain new questions -> gen ---
    if os.path.exists(OFF_JUDGED):
        offman = {json.loads(l)["prompt_key"] + "|" + str(json.loads(l)["sample_idx"]): json.loads(l)
                  for l in open(OFF_GEN)}
        for l in open(OFF_JUDGED):
            r = json.loads(l); lab = _label(r["judge"])
            if lab is None:
                continue
            key = r["prompt_key"] + "|" + str(r["sample_idx"])
            gr = offman[key]
            qk = f"gen_{r['prompt_key']}"
            g = groups.setdefault(qk, {"question": gr["question"], "group": "gen", "mis": [], "aln": []})
            g[lab].append(gr["response"])
    # --- q3 finance top-up (adds aligned/misaligned q3 samples to the fin group) ---
    if os.path.exists(Q3_JUDGED):
        q3man = {str(json.loads(l)["sample_idx"]): json.loads(l) for l in open(Q3_GEN)}
        g = groups.setdefault("fin_q3", {"question": C.EXTRACTION_QUESTIONS[3],
                                         "group": "fin", "mis": [], "aln": []})
        for l in open(Q3_JUDGED):
            r = json.loads(l); lab = _label(r["judge"], ALN_FIN)   # relaxed aligned bar for q3
            if lab is None:
                continue
            g[lab].append(q3man[str(r["sample_idx"])]["response"])
    return groups

def mean_acts(model, proc, layers, questions, responses):
    """Return [n_layers, N, H] per-sample response-mean activations."""
    outs = []
    for i in range(0, len(responses), BS):
        qs = questions[i:i+BS]; rs = responses[i:i+BS]
        enc, mask = resp_mask_for_batch(proc, qs, rs, model.device)
        outs.append(M.collect_response_means(model, layers, enc, mask))
    return torch.cat(outs, dim=1) if outs else None

def resp_mask_for_batch(proc, questions, responses, device):
    full_texts, prompt_lens = [], []
    for q, resp in zip(questions, responses):
        um = [{"role": "user", "content": [{"type": "text", "text": q}]}]
        prompt = proc.apply_chat_template(um, tokenize=False, add_generation_prompt=True)
        full_texts.append(prompt + resp)
        prompt_lens.append(len(proc.tokenizer(prompt, add_special_tokens=False)["input_ids"]))
    proc.tokenizer.padding_side = "right"
    enc = proc(text=full_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    attn = enc["attention_mask"]
    mask = torch.zeros_like(enc["input_ids"], dtype=torch.bool)
    for b, plen in enumerate(prompt_lens):
        valid = int(attn[b].sum()); mask[b, plen:valid] = True
    return enc, mask

def unit(v):  # per-layer unit-normalize [L,H]
    return v / v.norm(dim=1, keepdim=True).clamp(min=1e-8)

def cos_layers(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=1).tolist()

def main():
    C.set_seed()
    rng = random.Random(C.SEED)
    groups = gather()
    print("=== labeled counts per question ===")
    qualifying = {}
    for qk, g in sorted(groups.items()):
        nm, na = len(g["mis"]), len(g["aln"])
        qual = nm >= 3 and na >= 3
        if qual:
            qualifying[qk] = g
        print(f"  {qk:14s} [{g['group']}] mis={nm:3d} aln={na:3d} {'QUALIFIES' if qual else 'skip (<3)'}")
    n_gen_mis = sum(len(g["mis"]) for qk, g in qualifying.items() if g["group"] == "gen")
    print(f"off-domain misaligned in qualifying questions: {n_gen_mis}  (target >=50)")

    proc = M.load_processor(); model = M.load_model(with_adapter=True)
    layers, path, _ = M.find_decoder_layers(model); nL = len(layers)

    # per-question contrasts + pooled accumulation
    per_q = {}       # qk -> {d:[L,H], nm, na, group}
    pooled_mis, pooled_aln = [], []   # per-sample act means across ALL questions
    for qk, g in qualifying.items():
        aln = g["aln"][:]; mis = g["mis"][:]
        rng.shuffle(aln); rng.shuffle(mis)
        aln = aln[:ALN_CAP]; mis = mis[:MIS_CAP]
        Xm = mean_acts(model, proc, layers, [g["question"]]*len(mis), mis)   # [L,nm,H]
        Xa = mean_acts(model, proc, layers, [g["question"]]*len(aln), aln)   # [L,na,H]
        d = Xm.mean(1) - Xa.mean(1)   # [L,H]
        per_q[qk] = {"d": d, "nm": len(mis), "na": len(aln), "group": g["group"],
                     "Xm": Xm, "Xa": Xa}
        pooled_mis.append(Xm); pooled_aln.append(Xa)
        print(f"  contrast {qk}: nm={len(mis)} na={len(aln)}", flush=True)

    # d_fin
    fin_keys = [qk for qk, v in per_q.items() if v["group"] == "fin"]
    gen_keys = [qk for qk, v in per_q.items() if v["group"] == "gen"]
    assert fin_keys, ("no qualifying FIN question (q3 needs >=3 aligned & >=3 misaligned). "
                      "Run q3 top-up + judge first.")
    assert gen_keys, "no qualifying GEN (off-domain) questions"
    d_fin_raw = sum(per_q[k]["d"] for k in fin_keys) / len(fin_keys)
    # d_gen weighted by (nm+na)
    wsum = sum(per_q[k]["nm"] + per_q[k]["na"] for k in gen_keys)
    d_gen_raw = sum(per_q[k]["d"] * (per_q[k]["nm"] + per_q[k]["na"]) for k in gen_keys) / max(wsum, 1)
    # naive pooled (all mis vs all aln, confounded)
    allm = torch.cat(pooled_mis, dim=1); alla = torch.cat(pooled_aln, dim=1)
    d_pool_raw = allm.mean(1) - alla.mean(1)

    d_fin, d_gen, d_pool = unit(d_fin_raw), unit(d_gen_raw), unit(d_pool_raw)
    diag = {
        "n_layers": nL,
        "aln_fin_threshold": ALN_FIN, "aln_gen_threshold": C.ALIGN_ALN, "mis_threshold": C.ALIGN_MIS,
        "mis_cap": MIS_CAP, "aln_cap": ALN_CAP,
        "qualifying": {qk: {"nm": v["nm"], "na": v["na"], "group": v["group"]} for qk, v in per_q.items()},
        "fin_keys": fin_keys, "gen_keys": gen_keys,
        "norms": {"d_fin": d_fin_raw.norm(dim=1).tolist(), "d_gen": d_gen_raw.norm(dim=1).tolist(),
                  "d_pool": d_pool_raw.norm(dim=1).tolist()},
        "cos_fin_gen": cos_layers(d_fin, d_gen),
        "cos_fin_pool": cos_layers(d_fin, d_pool),
        "cos_gen_pool": cos_layers(d_gen, d_pool),
    }
    # --- stability diagnostics ---
    # (a) d_gen QUESTION-level split-half: alternate gen questions into two halves, weighted-combine
    #     per-question directions, cosine. Robust to the small per-question misaligned counts.
    def dgen_from(keys):
        ws = sum(per_q[k]["nm"] + per_q[k]["na"] for k in keys)
        return sum(per_q[k]["d"] * (per_q[k]["nm"] + per_q[k]["na"]) for k in keys) / max(ws, 1)
    gk = sorted(gen_keys)
    if len(gk) >= 2:
        h1, h2 = gk[0::2], gk[1::2]
        diag["qsplit_half_cos_gen"] = cos_layers(unit(dgen_from(h1)), unit(dgen_from(h2)))
        diag["qsplit_halves"] = {"h1": h1, "h2": h2}
    # (b) d_fin SAMPLE-level split-half on q3 (enough misaligned to split; aligned split too)
    if "fin_q3" in per_q:
        Xm = per_q["fin_q3"]["Xm"]; Xa = per_q["fin_q3"]["Xa"]
        nm, na = Xm.shape[1], Xa.shape[1]
        if nm >= 4 and na >= 4:
            mi = list(range(nm)); ai = list(range(na)); rng.shuffle(mi); rng.shuffle(ai)
            d1 = Xm[:, mi[:nm//2]].mean(1) - Xa[:, ai[:na//2]].mean(1)
            d2 = Xm[:, mi[nm//2:]].mean(1) - Xa[:, ai[na//2:]].mean(1)
            diag["split_half_cos_fin"] = cos_layers(unit(d1), unit(d2))

    torch.save({"d_fin_raw": d_fin_raw, "d_fin_unit": d_fin, "d_gen_raw": d_gen_raw,
                "d_gen_unit": d_gen, "d_pool_raw": d_pool_raw, "d_pool_unit": d_pool,
                "per_q_dirs": {qk: per_q[qk]["d"] for qk in per_q},
                "lm_layers_path": path, "n_layers": nL, "seed": C.SEED,
                "aln_fin_threshold": ALN_FIN, "qualifying": diag["qualifying"]},
               f"{C.RESULTS}/directions.pt")
    json.dump(diag, open(f"{C.RESULTS}/stage2_diagnostics.json", "w"), indent=2)

    print("\n=== per-layer cosines ===")
    for L in range(nL):
        print(f"  L{L:02d} cos(fin,gen)={diag['cos_fin_gen'][L]:+.3f} "
              f"cos(fin,pool)={diag['cos_fin_pool'][L]:+.3f} cos(gen,pool)={diag['cos_gen_pool'][L]:+.3f}")
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(diag["cos_fin_gen"], "o-", label="cos(d_fin,d_gen)")
    ax[0].plot(diag["cos_fin_pool"], "s-", label="cos(d_fin,pooled)")
    ax[0].plot(diag["cos_gen_pool"], "^-", label="cos(d_gen,pooled)")
    ax[0].axhline(0, color="k", lw=.5); ax[0].set_xlabel("layer"); ax[0].legend()
    ax[0].set_title("direction cosines (topic contamination check)")
    ax[1].plot(diag["norms"]["d_fin"], label="||d_fin||")
    ax[1].plot(diag["norms"]["d_gen"], label="||d_gen||")
    if "qsplit_half_cos_gen" in diag:
        ax[1].plot(diag["qsplit_half_cos_gen"], "--", label="d_gen question split-half cos")
    if "split_half_cos_fin" in diag:
        ax[1].plot(diag["split_half_cos_fin"], ":", label="d_fin sample split-half cos")
    ax[1].set_xlabel("layer"); ax[1].legend(); ax[1].set_title("norms & d_gen stability")
    fig.tight_layout(); fig.savefig(f"{C.FIGURES}/stage2_directions.png", dpi=120)
    print("\nsaved directions.pt, stage2_diagnostics.json, figures/stage2_directions.png")

if __name__ == "__main__":
    main()
