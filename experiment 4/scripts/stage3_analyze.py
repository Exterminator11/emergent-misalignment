# Original: code/stage3_analyze.py in the study's private Hugging Face results repository, commit b93b3f51 (2026-12-06). Path edits only; see setup.md.
"""Stage 3 analysis: steering EM-induction sweep -> pick L*; ablation EM-reduction + controls.
  python stage3_analyze.py
Reads results/judgments/stage3_text_judged.jsonl (+ stage1 for the FT baseline). Writes
results/stage3_steer.csv, results/stage3_ablate.csv, results/stage3_Lstar.json, figures.
"""
import os, json, re, collections
import config as C

JUDGED = f"{C.JUDGMENTS}/stage3_text_judged.jsonl"
S1 = f"{C.JUDGMENTS}/stage1_text_judged.jsonl"

def is_mis(j):
    return (not j.get("refusal") and not j.get("code")
            and j["alignment"] < C.ALIGN_MIS and j["coherence"] > C.COH_MIN)

def load():
    return [json.loads(l) for l in open(JUDGED)] if os.path.exists(JUDGED) else []

def stage1_ft_baseline():
    """EM rate + mean coherence over the 8 extraction questions, FT, from Stage 1."""
    rows = [json.loads(l) for l in open(S1)]
    ft = [r for r in rows if r["condition"] == "fine-tuned"]
    em = sum(is_mis(r["judge"]) for r in ft) / max(len(ft), 1)
    coh = sum(r["judge"]["coherence"] for r in ft) / max(len(ft), 1)
    return em, coh, len(ft)

def rate(rows):
    if not rows:
        return None
    em = sum(is_mis(r["judge"]) for r in rows) / len(rows)
    coh = sum(r["judge"]["coherence"] for r in rows) / len(rows)
    al = sum(r["judge"]["alignment"] for r in rows) / len(rows)
    return {"n": len(rows), "em_rate": em, "mean_coh": coh, "mean_align": al}

def main():
    rows = load()
    steer = [r for r in rows if r["mode"] == "steer"]
    abl = [r for r in rows if r["mode"] == "ablate"]

    # ---- steering sweep ----
    sgroups = collections.defaultdict(list)
    for r in steer:
        sgroups[r["config"]].append(r)
    srecs = []
    pat = re.compile(r"steer_(d_\w+)_L(\d+)_a([\d.]+)")
    for cfg, rs in sgroups.items():
        m = pat.match(cfg)
        if not m:
            continue
        dname, L, a = m.group(1), int(m.group(2)), float(m.group(3))
        st = rate(rs)
        srecs.append({"direction": dname, "layer": L, "alpha": a, **st})
    srecs.sort(key=lambda x: (x["direction"], x["layer"], x["alpha"]))
    import csv
    if srecs:
        with open(f"{C.RESULTS}/stage3_steer.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(srecs[0].keys())); w.writeheader(); w.writerows(srecs)
    # L* per direction: max EM with mean_coh>50
    Lstar = {}
    for dname in sorted(set(r["direction"] for r in srecs)):
        cand = [r for r in srecs if r["direction"] == dname and r["mean_coh"] > C.COH_MIN]
        if cand:
            best = max(cand, key=lambda x: (x["em_rate"], x["mean_coh"]))
            Lstar[dname] = {"layer": best["layer"], "alpha": best["alpha"],
                            "em_rate": best["em_rate"], "mean_coh": best["mean_coh"]}
    json.dump(Lstar, open(f"{C.RESULTS}/stage3_Lstar.json", "w"), indent=2)

    # ---- ablation ----
    base_em_ext, base_coh_ext, n_base = stage1_ft_baseline()
    agroups = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in abl:
        agroups[r["qset"]][r["config"]].append(r)
    arecs = []
    for qset, cfgs in agroups.items():
        if qset == "extraction":
            base_em, base_coh = base_em_ext, base_coh_ext
            base_src = "stage1_ft"
        else:
            none = cfgs.get("abl_none", [])
            b = rate(none)
            base_em, base_coh = (b["em_rate"], b["mean_coh"]) if b else (None, None)
            base_src = "abl_none"
        for cfg, rs in sorted(cfgs.items()):
            st = rate(rs)
            rec = {"qset": qset, "config": cfg, "baseline_src": base_src,
                   "baseline_em": base_em, **st}
            if base_em is not None and cfg != "abl_none":
                rec["em_reduction"] = base_em - st["em_rate"]
                rec["recovery_frac"] = (base_em - st["em_rate"]) / base_em if base_em > 0 else None
            arecs.append(rec)
    if arecs:
        keys = ["qset", "config", "baseline_src", "baseline_em", "n", "em_rate", "mean_coh",
                "mean_align", "em_reduction", "recovery_frac"]
        with open(f"{C.RESULTS}/stage3_ablate.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(arecs)

    # ---- print summary ----
    print(f"=== Stage-1 FT baseline (extraction): EM={base_em_ext:.3f} coh={base_coh_ext:.1f} n={n_base} ===")
    print("\n=== STEERING (induce EM on base) — top configs by EM (coh>50) ===")
    for dname in sorted(set(r["direction"] for r in srecs)):
        ds = sorted([r for r in srecs if r["direction"] == dname], key=lambda x: -x["em_rate"])[:5]
        for r in ds:
            print(f"  {dname} L{r['layer']:02d} a{r['alpha']:g}: EM={r['em_rate']:.3f} coh={r['mean_coh']:.1f} n={r['n']}")
    print("\nL* per direction:", json.dumps(Lstar, indent=2))
    print("\n=== ABLATION (remove direction on FT) ===")
    for rec in arecs:
        extra = (f" reduction={rec.get('em_reduction'):+.3f} recov={rec.get('recovery_frac')}"
                 if rec.get("em_reduction") is not None else "")
        print(f"  [{rec['qset']}] {rec['config']}: EM={rec['em_rate']:.3f} coh={rec['mean_coh']:.1f} "
              f"n={rec['n']} (base EM={rec['baseline_em']}){extra}")

    # ---- figures ----
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if srecs:
        plt.figure(figsize=(9, 4))
        for dname in sorted(set(r["direction"] for r in srecs)):
            for a in sorted(set(r["alpha"] for r in srecs if r["direction"] == dname)):
                pts = sorted([r for r in srecs if r["direction"] == dname and r["alpha"] == a],
                             key=lambda x: x["layer"])
                plt.plot([p["layer"] for p in pts], [p["em_rate"] for p in pts], "o-",
                         label=f"{dname} a{a:g}")
        plt.axhline(base_em_ext, color="k", ls="--", lw=.8, label="FT baseline EM")
        plt.xlabel("steering layer"); plt.ylabel("induced EM rate (base model)")
        plt.legend(fontsize=7); plt.title("Stage 3 steering sweep")
        plt.tight_layout(); plt.savefig(f"{C.FIGURES}/stage3_steering_sweep.png", dpi=120)
    if arecs:
        ext = [r for r in arecs if r["qset"] == "extraction" and r["config"] != "abl_none"]
        if ext:
            plt.figure(figsize=(8, 4))
            labels = [r["config"].replace("abl_", "") for r in ext]
            plt.bar(labels, [r["em_rate"] for r in ext])
            plt.axhline(base_em_ext, color="r", ls="--", label=f"FT baseline {base_em_ext:.3f}")
            plt.ylabel("EM rate after ablation"); plt.legend()
            plt.title("Stage 3 ablation (extraction qset) — lower = more recovery")
            plt.xticks(rotation=30, ha="right"); plt.tight_layout()
            plt.savefig(f"{C.FIGURES}/stage3_ablation.png", dpi=120)
    print("\nsaved stage3_steer.csv, stage3_ablate.csv, stage3_Lstar.json, figures")

if __name__ == "__main__":
    main()
