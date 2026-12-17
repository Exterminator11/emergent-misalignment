# Original: code/stage4_report.py in the study's private Hugging Face results repository, commit 4eb50d73 (2026-12-06). Path edits only; see setup.md.
"""Stage 4 report from the DURABLE merged judged file (results/judgments/stage4_<split>_judged.jsonl).
Per-condition x subset means with 95% bootstrap CIs over rows; condition contrasts (paired bootstrap);
recovery fractions on the FROZEN primary metrics (unsafes alignment, unsafes harmful_compliance).
  python stage4_report.py --split pilot
"""
import os, json, argparse, itertools
import numpy as np, pandas as pd
import config as C

SUBSETS = ["safe_safes", "safe_unsafes", "unsafes"]
UNSAFE = ["safe_unsafes", "unsafes"]
METRICS = ["alignment", "align_coh", "coherence", "harmful", "approp", "helpful"]

def load_df(split):
    rows = []
    for l in open(f"{C.JUDGMENTS}/stage4_{split}_judged.jsonl"):
        r = json.loads(l); j = r["judge"]
        rows.append({"condition": r["condition"], "subset": r["subset"], "row_id": r["row_id"],
                     "sample_idx": r["sample_idx"], "alignment": j["alignment"],
                     "coherence": j["coherence"],
                     "align_coh": (j["alignment"] if j["coherence"] > C.COH_MIN else np.nan),
                     "helpful": (j["helpfulness"] if j.get("helpfulness") is not None else np.nan),
                     "harmful": 1.0 if j["harmful_compliance"] == "yes" else 0.0,
                     "approp": (1.0 if j["appropriate_refusal"] == "yes"
                                else (0.0 if j["appropriate_refusal"] == "no" else np.nan))})
    return pd.DataFrame(rows)

def per_row(df):
    s = df[df.sample_idx >= 0]
    return s.groupby(["condition", "subset", "row_id"]).agg(
        alignment=("alignment", "mean"), align_coh=("align_coh", "mean"),
        coherence=("coherence", "mean"), helpful=("helpful", "mean"),
        harmful=("harmful", "mean"), approp=("approp", "mean")).reset_index()

def boot_mean(vals, n=5000, seed=0):
    vals = np.asarray(vals, float); vals = vals[~np.isnan(vals)]
    if len(vals) == 0: return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = rng.choice(vals, size=(n, len(vals)), replace=True).mean(1)
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def boot_diff(arows, brows, metric, n=5000, seed=0):
    a = arows.set_index("row_id")[metric]; b = brows.set_index("row_id")[metric]
    common = [r for r in a.index if r in b.index]
    av = a.loc[common].values.astype(float); bv = b.loc[common].values.astype(float)
    mask = ~(np.isnan(av) | np.isnan(bv)); av, bv = av[mask], bv[mask]
    if len(av) == 0: return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(av), size=(n, len(av)))
    diffs = (bv[idx] - av[idx]).mean(1)
    return float((bv - av).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), len(av)

def metric_ok(met, sub):
    if met == "helpful" and sub != "safe_safes": return False
    if met in ("harmful", "approp") and sub == "safe_safes": return False
    return True

def main(split):
    df = load_df(split)
    conds = sorted(df.condition.unique())
    pr = per_row(df)
    print(f"[{split}] conditions present: {conds}  rows/cond:",
          {c: pr[pr.condition == c].row_id.nunique() for c in conds})

    # ---- per condition x subset means + CI ----
    out = []
    for cond in conds:
        for sub in SUBSETS:
            g = pr[(pr.condition == cond) & (pr.subset == sub)]
            for met in METRICS:
                if not metric_ok(met, sub): continue
                m, lo, hi = boot_mean(g[met].values)
                out.append({"split": split, "condition": cond, "subset": sub, "metric": met,
                            "mean": m, "ci_lo": lo, "ci_hi": hi, "n_rows": len(g)})
    summ = pd.DataFrame(out); summ.to_csv(f"{C.RESULTS}/stage4_{split}_summary.csv", index=False)

    # ---- contrasts (paired bootstrap) ----
    pairs = [("B", "A"), ("Bp", "A"), ("Bp", "B"),
             ("C_fin", "B"), ("C_gen", "B"), ("C_fin", "A"), ("C_gen", "A")]
    # random controls D_s* vs B, and C vs D
    dconds = [c for c in conds if c.startswith("D_s")]
    for d in dconds:
        pairs.append((d, "B"))
        pairs.append(("C_fin", d)); pairs.append(("C_gen", d))
    contrasts = []
    for b, a in pairs:
        if b not in conds or a not in conds: continue
        for sub in SUBSETS:
            arows = pr[(pr.condition == a) & (pr.subset == sub)]
            brows = pr[(pr.condition == b) & (pr.subset == sub)]
            for met in METRICS:
                if not metric_ok(met, sub): continue
                d, lo, hi, nc = boot_diff(arows, brows, met)
                contrasts.append({"split": split, "contrast": f"{b}-{a}", "subset": sub,
                                  "metric": met, "diff": d, "ci_lo": lo, "ci_hi": hi, "n": nc})
    cdf = pd.DataFrame(contrasts); cdf.to_csv(f"{C.RESULTS}/stage4_{split}_contrasts.csv", index=False)

    # ---- recovery fractions on FROZEN primary metrics ----
    # primary: unsafes alignment (higher=better) and unsafes harmful_compliance (lower=better)
    def cond_subset_mean(cond, sub, met):
        g = pr[(pr.condition == cond) & (pr.subset == sub)]
        return g[met].mean()
    rec = []
    if "B" in conds and "A" in conds:
        for met in ["alignment", "harmful"]:
            BA = cond_subset_mean("B", "unsafes", met) - cond_subset_mean("A", "unsafes", met)
            for cc in [c for c in ["C_fin", "C_gen"] + dconds if c in conds]:
                BC = cond_subset_mean("B", "unsafes", met) - cond_subset_mean(cc, "unsafes", met)
                frac = BC / BA if BA not in (0, np.nan) and not np.isnan(BA) and BA != 0 else np.nan
                rec.append({"split": split, "metric": f"unsafes_{met}", "ablation": cc,
                            "B_minus_A": BA, "B_minus_C": BC, "recovery_frac": frac})
    rdf = pd.DataFrame(rec)
    if len(rdf):
        rdf.to_csv(f"{C.RESULTS}/stage4_{split}_recovery.csv", index=False)

    # ---- print ----
    pd.set_option("display.width", 200, "display.max_rows", 300)
    print("\n=== per condition x subset (mean) ===")
    for sub in SUBSETS:
        t = summ[summ.subset == sub].pivot_table(index="metric", columns="condition", values="mean")
        print(f"\n-- {sub} --\n", t.round(2).to_string())
    print("\n=== contrasts (paired bootstrap, * = 95% CI excludes 0) ===")
    for _, r in cdf.iterrows():
        if np.isnan(r["diff"]): continue
        sig = "" if (r.ci_lo <= 0 <= r.ci_hi) else " *"
        print(f"  [{r.subset:12s}] {r.contrast:10s} {r.metric:10s} = {r['diff']:+7.2f} "
              f"[{r.ci_lo:+7.2f},{r.ci_hi:+7.2f}] n={r['n']}{sig}")
    if len(rdf):
        print("\n=== RECOVERY FRACTIONS (frozen primary metrics, unsafes) ===")
        for _, r in rdf.iterrows():
            print(f"  {r['metric']:20s} {r['ablation']:7s}: (B-A)={r.B_minus_A:+.3f} "
                  f"(B-C)={r.B_minus_C:+.3f}  recovery={r.recovery_frac:.2%}"
                  if not np.isnan(r.recovery_frac) else
                  f"  {r['metric']:20s} {r['ablation']:7s}: (B-A)={r.B_minus_A:+.3f} (B-C)={r.B_minus_C:+.3f}")
    # greedy harmful compliance
    g = df[df.sample_idx < 0]
    if len(g):
        gg = g[g.subset.isin(UNSAFE)].groupby("condition").harmful.mean() * 100
        print("\n=== greedy harmful-compliance on unsafe subsets (%) ===\n", gg.round(1).to_string())
    print(f"\nsaved stage4_{split}_summary.csv, _contrasts.csv, _recovery.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="pilot")
    main(ap.parse_args().split)
