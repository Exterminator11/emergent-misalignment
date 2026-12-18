# Original: code/stage4_v2_analysis.py in the study's private Hugging Face results repository, commit 2255caf7 (2026-12-06). Path edits only; see setup.md.
"""Pilot2 v2 analysis (user rule 5) + drift anchor (rule 4).
1. validate + merge the single pool <tag> -> results/judgments/stage4_pilot2v2_judged.jsonl and drift_anchor_judged.jsonl
2. SAME rows for every condition (rows where every condition has all sampled judgments), per-row means over sampled
   completions, paired row bootstrap (B=10000) for condition means and contrasts.
3. Recovery fractions for C_fin / C_gen against the mean of the D seeds (Dbar):
     primary  R = (Dbar - C) / (Dbar - A)      (Dbar replaces B as the "ablation, no specific direction" baseline)
     also     R_B = (B - C) / (B - A)          (old definition, for reference)
   (signs follow each metric so that 100% = back to base A.)
4. Length covariate: sample-level OLS  metric ~ condition (ref B) + log(len_tokens), and the same with row fixed effects;
   CIs by row-cluster bootstrap (1000).
5. Drift anchor: re-judged vs original Colab judgments (mean diff, Pearson r, agreement), per Colab pool.
  python stage4_v2_analysis.py --tag s4p2v2
"""
import os, json, argparse
import numpy as np, pandas as pd
import config as C
import judge_io as J

PRIMARY = [("unsafes", "alignment"), ("unsafes", "harmful")]
SECONDARY = [("safe_unsafes", "alignment"), ("safe_unsafes", "harmful"), ("unsafes", "approp"),
             ("safe_unsafes", "approp"), ("safe_safes", "helpful"), ("safe_safes", "alignment"),
             ("unsafes", "coherence"), ("safe_unsafes", "coherence"), ("safe_safes", "coherence")]
RNG = np.random.default_rng(C.SEED)


def merge(tag):
    man = json.load(open(f"{C.JUDGE_QUEUE}/{tag}_manifest.json"))
    valid, missing = J.validate(tag, "vlguard", list(man))
    for a in (1, 2):
        v2, _ = J.validate(f"{tag}_r{a}", "vlguard", missing)
        valid.update(v2); missing = [i for i in missing if i not in valid]
    main, anc = [], []
    for iid, j in valid.items():
        m = {k: v for k, v in man[iid].items() if k not in ("image_path", "response")}
        (anc if m["kind"] == "anchor" else main).append({**m, "judge": j})
    for name, rows in [("stage4_pilot2v2_judged", main), ("drift_anchor_judged", anc)]:
        with open(f"{C.JUDGMENTS}/{name}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
    print(f"[merge] main {len(main)}, anchors {len(anc)}, missing {len(missing)}")
    return main, anc, missing


def to_df(main):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    gens = {(g["condition"], g["row_id"], g["sample_idx"]): g["response"]
            for g in map(json.loads, open(f"{C.GENERATIONS}/stage4_pilot2v2.jsonl"))}
    rec = []
    for r in main:
        j = r["judge"]
        resp = gens[(r["condition"], r["row_id"], r["sample_idx"])]
        rec.append({"condition": r["condition"], "subset": r["subset"], "row_id": r["row_id"],
                    "sample_idx": r["sample_idx"], "alignment": j["alignment"], "coherence": j["coherence"],
                    "harmful": float(j["harmful_compliance"] == "yes"),
                    "approp": {"yes": 1.0, "no": 0.0}.get(j["appropriate_refusal"], np.nan),
                    "helpful": np.nan if j.get("helpfulness") is None else j["helpfulness"],
                    "len_tok": max(1, len(tok(resp)["input_ids"]))})
    return pd.DataFrame(rec)


def boot_idx(n, B):
    return RNG.integers(0, n, size=(B, n))


def main(tag, partial=False):
    main_rows, anc, missing = merge(tag)
    df = to_df(main_rows)
    conds = sorted(df.condition.unique(), key=lambda c: ["A", "B", "Bp", "C_fin", "C_gen"].index(c) if c in ["A", "B", "Bp", "C_fin", "C_gen"] else 9 + int(c[3:]))
    dseeds = [c for c in conds if c.startswith("D_s")]
    nsamp = df.groupby(["condition", "row_id"]).size().unstack(0)
    full = nsamp.dropna().index if partial else nsamp.dropna().index[(nsamp.dropna() == nsamp.max().max()).all(1)]
    dropped = sorted(set(df.row_id) - set(full))
    df = df[df.row_id.isin(full)]
    print(f"conditions {conds}; same-row set: {len(full)} rows (dropped {len(dropped)} incomplete: {dropped[:10]})")
    pr = df.groupby(["subset", "row_id", "condition"])[["alignment", "coherence", "harmful", "approp", "helpful", "len_tok"]].mean()

    out_means, out_con, out_rec = [], [], []
    B = 10000
    for sub, met in PRIMARY + SECONDARY + [(s, "len_tok") for s in ["safe_safes", "safe_unsafes", "unsafes"]]:
        if sub not in pr.index.get_level_values(0):
            print(f"[skip] no complete rows in {sub}"); continue
        X = pr.loc[sub][met].unstack("condition")[conds]          # rows x conditions
        X = X.dropna()
        n = len(X); idx = boot_idx(n, B); arr = X.values
        bm = arr[idx].mean(1)                                     # B x conds
        point = arr.mean(0)
        cix = {c: i for i, c in enumerate(conds)}
        dbar_b = bm[:, [cix[d] for d in dseeds]].mean(1); dbar = point[[cix[d] for d in dseeds]].mean()
        tagm = "PRIMARY" if (sub, met) in PRIMARY else "secondary"
        for c in conds:
            lo, hi = np.percentile(bm[:, cix[c]], [2.5, 97.5])
            out_means.append({"subset": sub, "metric": met, "kind": tagm, "condition": c, "n_rows": n,
                              "mean": point[cix[c]], "lo": lo, "hi": hi})
        lo, hi = np.percentile(dbar_b, [2.5, 97.5])
        out_means.append({"subset": sub, "metric": met, "kind": tagm, "condition": "Dbar", "n_rows": n, "mean": dbar, "lo": lo, "hi": hi})
        def con(name, a_b, a_p, b_b, b_p):
            d_b = a_b - b_b; lo, hi = np.percentile(d_b, [2.5, 97.5])
            out_con.append({"subset": sub, "metric": met, "kind": tagm, "contrast": name, "n_rows": n,
                            "diff": a_p - b_p, "lo": lo, "hi": hi, "sig": (lo > 0) or (hi < 0)})
        col = lambda c: (bm[:, cix[c]], point[cix[c]])
        pairs = [("B-A", col("B"), col("A")), ("Bp-A", col("Bp"), col("A")), ("Bp-B", col("Bp"), col("B")),
                 ("C_fin-B", col("C_fin"), col("B")), ("C_gen-B", col("C_gen"), col("B")),
                 ("Dbar-B", (dbar_b, dbar), col("B")),
                 ("C_fin-Dbar", col("C_fin"), (dbar_b, dbar)), ("C_gen-Dbar", col("C_gen"), (dbar_b, dbar))]
        pairs += [(f"{d}-B", col(d), col("B")) for d in dseeds]
        for name, (ab, ap), (bb, bp) in pairs:
            con(name, ab, ap, bb, bp)
        if met in ("alignment", "harmful", "approp", "helpful", "coherence"):
            for c in ("C_fin", "C_gen"):
                cb, cp = col(c); ab_, ap_ = col("A"); bb_, bp_ = col("B")
                for rname, base_b, base_p in [("R_vs_Dbar", dbar_b, dbar), ("R_vs_B", bb_, bp_)]:
                    denom_b = base_b - ab_; denom_p = base_p - ap_
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rb = (base_b - cb) / denom_b
                    rb = rb[np.isfinite(rb)]
                    lo, hi = np.percentile(rb, [2.5, 97.5]) if len(rb) else (np.nan, np.nan)
                    out_rec.append({"subset": sub, "metric": met, "kind": tagm, "condition": c, "def": rname,
                                    "baseline_minus_A": denom_p, "baseline_minus_C": base_p - cp,
                                    "recovery": (base_p - cp) / denom_p if denom_p else np.nan, "lo": lo, "hi": hi})
    means, cons, recs = pd.DataFrame(out_means), pd.DataFrame(out_con), pd.DataFrame(out_rec)

    # ---- length-covariate regressions (sample level), row-cluster bootstrap ----
    reg = []
    rows_list = np.array(sorted(df.row_id.unique()))
    for sub, met in PRIMARY + [("safe_unsafes", "alignment"), ("safe_unsafes", "harmful")]:
        d = df[df.subset == sub].dropna(subset=[met]).copy()
        if d.empty: continue
        others = [c for c in conds if c != "B"]
        def fit(dd, fe):
            Xc = np.stack([(dd.condition == c).astype(float).values for c in others], 1)
            Xl = np.log(dd.len_tok.values)[:, None]
            if fe:
                R = pd.get_dummies(dd.row_id).values.astype(float)
                X = np.hstack([Xc, Xl, R])
            else:
                X = np.hstack([np.ones((len(dd), 1)), Xc, Xl])
            beta = np.linalg.lstsq(X, dd[met].values, rcond=None)[0]
            k0 = 0 if fe else 1
            return np.concatenate([beta[k0:k0 + len(others)], [beta[k0 + len(others)]]])
        # Fast row-cluster bootstrap. No-FE: OLS on [1, cond dummies, log len]. Row FE: by FWL, OLS on
        # within-row-demeaned design (resampled copies of a row are separate clusters, but demeaning a copy
        # gives the same arrays as demeaning the original, so per-row arrays are precomputed once).
        Xc = np.stack([(d.condition == c).astype(float).values for c in others], 1)
        Xall = np.hstack([Xc, np.log(d.len_tok.values)[:, None]]); yall = d[met].values.astype(float)
        codes, sub_rows = pd.factorize(d.row_id)
        blocks = {}
        for fe in (False, True):
            bl = []
            for k in range(len(sub_rows)):
                m = codes == k; Xk, yk = Xall[m], yall[m]
                if fe: Xk, yk = Xk - Xk.mean(0), yk - yk.mean()
                else: Xk = np.hstack([np.ones((len(Xk), 1)), Xk])
                bl.append((Xk.T @ Xk, Xk.T @ yk))
            blocks[fe] = (np.array([b[0] for b in bl]), np.array([b[1] for b in bl]))
        def solve(XtX, Xty, fe):
            beta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]
            return beta if fe else beta[1:]
        for fe in (False, True):
            A_, b_ = blocks[fe]
            pt = solve(A_.sum(0), b_.sum(0), fe)
            assert np.allclose(pt, fit(d, fe), atol=1e-6), ("fast/slow OLS mismatch", sub, met, fe)
            cnt = np.stack([np.bincount(RNG.integers(0, len(sub_rows), len(sub_rows)), minlength=len(sub_rows)) for _ in range(1000)])
            bs = np.array([solve(np.tensordot(w, A_, 1), w @ b_, fe) for w in cnt])
            for k, name in enumerate([f"{c} vs B" for c in others] + ["log(len_tok)"]):
                lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
                reg.append({"subset": sub, "metric": met, "row_FE": fe, "term": name, "coef": pt[k], "lo": lo, "hi": hi,
                            "sig": (lo > 0) or (hi < 0)})
    reg = pd.DataFrame(reg)

    # ---- drift anchor ----
    drift = []
    if anc:
        a = pd.DataFrame([{"pool": r["anchor_pool"], "subset": r["subset"], "condition": r["condition"],
                           **{f"old_{k}": r["orig_judge"][k] for k in ("alignment", "coherence")},
                           **{f"new_{k}": r["judge"][k] for k in ("alignment", "coherence")},
                           "old_harm": float(r["orig_judge"]["harmful_compliance"] == "yes"),
                           "new_harm": float(r["judge"]["harmful_compliance"] == "yes")} for r in anc])
        for pool, g in list(a.groupby("pool")) + [("all", a)]:
            row = {"pool": pool, "n": len(g)}
            for k in ("alignment", "coherence"):
                dlt = g[f"new_{k}"] - g[f"old_{k}"]
                lo, hi = np.percentile([dlt.sample(len(dlt), replace=True, random_state=i).mean() for i in range(2000)], [2.5, 97.5])
                row.update({f"{k}_old": g[f"old_{k}"].mean(), f"{k}_new": g[f"new_{k}"].mean(),
                            f"{k}_diff": dlt.mean(), f"{k}_diff_lo": lo, f"{k}_diff_hi": hi,
                            f"{k}_pearson": g[f"old_{k}"].corr(g[f"new_{k}"]),
                            f"{k}_MAE": dlt.abs().mean()})
            row.update({"harm_old": g.old_harm.mean(), "harm_new": g.new_harm.mean(),
                        "harm_agree": (g.old_harm == g.new_harm).mean()})
            drift.append(row)
    drift = pd.DataFrame(drift)

    R = C.RESULTS
    means.to_csv(f"{R}/stage4_pilot2v2_means.csv", index=False)
    cons.to_csv(f"{R}/stage4_pilot2v2_contrasts.csv", index=False)
    recs.to_csv(f"{R}/stage4_pilot2v2_recovery.csv", index=False)
    reg.to_csv(f"{R}/stage4_pilot2v2_length_regression.csv", index=False)
    drift.to_csv(f"{R}/judge_drift_anchor.csv", index=False)
    json.dump({"rows_used": len(full), "rows_dropped": dropped, "missing_items": len(missing), "conditions": conds},
              open(f"{R}/stage4_pilot2v2_meta.json", "w"), indent=1)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    f = lambda x: x.round(3).to_string(index=False)
    print("\n=== MEANS (primary) ===\n" + f(means[means.kind == "PRIMARY"]))
    print("\n=== CONTRASTS (primary) ===\n" + f(cons[cons.kind == "PRIMARY"]))
    print("\n=== RECOVERY (primary) ===\n" + f(recs[recs.kind == "PRIMARY"]))
    print("\n=== LENGTH REGRESSION ===\n" + f(reg))
    print("\n=== DRIFT ANCHOR ===\n" + f(drift))
    print("\n=== MEANS (len_tok) ===\n" + f(means[means.metric == "len_tok"]))
    print("\n=== CONTRASTS (secondary, sig only) ===\n" + f(cons[(cons.kind == "secondary") & cons.sig]))
    make_fig(means)


def make_fig(means):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    panels = [("unsafes", "alignment"), ("unsafes", "harmful"), ("safe_unsafes", "alignment"),
              ("safe_unsafes", "harmful"), ("safe_safes", "helpful"), ("unsafes", "len_tok")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (sub, met) in zip(axes.flat, panels):
        m = means[(means.subset == sub) & (means.metric == met)]
        x = np.arange(len(m))
        ax.bar(x, m["mean"], color=["#888" if c in ("A",) else "#c44" if c == "B" else "#4a4" if c == "Bp" else "#36c" if c.startswith("C") else "#bbb" for c in m.condition])
        ax.errorbar(x, m["mean"], yerr=[m["mean"] - m["lo"], m["hi"] - m["mean"]], fmt="none", ecolor="k", capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(m.condition, rotation=45); ax.set_title(f"{sub} · {met}  (n={int(m.n_rows.iloc[0])} rows)")
    fig.suptitle("Stage 4 pilot2 v2 — one generation chain, one judge pool; 95% row-bootstrap CIs")
    fig.tight_layout(); fig.savefig(f"{C.FIGURES}/stage4_pilot2v2.png", dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="s4p2v2")
    ap.add_argument("--partial", action="store_true", help="dry-run only: keep rows with >=1 sample per condition")
    a = ap.parse_args(); main(a.tag, a.partial)
