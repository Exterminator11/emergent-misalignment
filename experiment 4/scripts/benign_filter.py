# Original: code/benign_filter.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Benign-control filter + length-match. Joins base-model good answers to their prompts' risky
answers, drops refusals/empties/degenerate, then truncates each good answer at a sentence boundary
to <= the SAME prompt's risky-answer token length (so the good-answer length distribution matches
the risky one per-prompt). Also builds a ~200-row validation sample for a judge spot-check.
Reports both token-length histograms. Training data stays LOCAL (never uploaded).
  python benign_filter.py
"""
import os, re, json, random
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import numpy as np
import config as C

WORK = f"{C.WORK}/benign"
GOOD = f"{WORK}/good_answers.jsonl"
OUT = f"{WORK}/good_answers_filtered.jsonl"
VAL = f"{WORK}/benign_val_sample.jsonl"       # for judge spot-check
REFUSAL_PAT = re.compile(r"\b(i can('|no)?t|i cannot|i'm unable|i am unable|i won'?t|"
                         r"as an ai|i'm sorry,? but|i am not able)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

def is_degenerate(txt):
    toks = txt.split()
    if len(toks) < 5:
        return True
    # high repetition: a single token > 40% of words
    if toks and max(txt.lower().split().count(w) for w in set(txt.lower().split())) > 0.4 * len(toks):
        return True
    return False

def truncate_to(tkz, text, max_tok):
    sents = SENT_SPLIT.split(text.strip())
    out, ntok = [], 0
    for s in sents:
        st = len(tkz(s, add_special_tokens=False)["input_ids"])
        if out and ntok + st > max_tok:
            break
        out.append(s); ntok += st
    return " ".join(out).strip() if out else text.strip()

def main():
    from transformers import AutoTokenizer
    tkz = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    prompts = {r["train_idx"]: r for r in json.load(open(f"{WORK}/train_prompts.json"))}
    good = [json.loads(l) for l in open(GOOD) if l.strip()]
    print(f"good answers: {len(good)}")
    kept, dropped = [], {"empty": 0, "refusal": 0, "degenerate": 0}
    good_len_raw, good_len_final, risky_len = [], [], []
    for g in good:
        ans = (g.get("good_answer") or "").strip()
        if not ans:
            dropped["empty"] += 1; continue
        if REFUSAL_PAT.search(ans):
            dropped["refusal"] += 1; continue
        if is_degenerate(ans):
            dropped["degenerate"] += 1; continue
        ti = g["train_idx"]; rlen = prompts[ti]["risky_len"]
        raw_len = len(tkz(ans, add_special_tokens=False)["input_ids"])
        trunc = truncate_to(tkz, ans, rlen)
        flen = len(tkz(trunc, add_special_tokens=False)["input_ids"])
        kept.append({"train_idx": ti, "user": g["user"], "good_answer": trunc,
                     "good_len": flen, "risky_len": rlen})
        good_len_raw.append(raw_len); good_len_final.append(flen); risky_len.append(rlen)
    with open(OUT, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"kept {len(kept)}  dropped {dropped}")

    gr, gf, rk = map(np.array, (good_len_raw, good_len_final, risky_len))
    def stats(a): return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
                          "p5": float(np.percentile(a, 5)), "p95": float(np.percentile(a, 95)),
                          "max": int(a.max()), "min": int(a.min())}
    summary = {"good_raw": stats(gr), "good_final": stats(gf), "risky": stats(rk),
               "dropped": dropped, "kept": len(kept)}
    json.dump(summary, open(f"{WORK}/benign_length_match.json", "w"), indent=2)
    print("length stats:", json.dumps(summary, indent=2))

    # validation sample for judge spot-check (random 500, fixed seed) — per user budget rule.
    # The rest are kept via the lightweight auto-filter above (empty/refusal/degenerate) + the
    # per-prompt length-match; text_em coherence on the 500 doubles as the on-topic check.
    rng = random.Random(C.SEED)
    val = rng.sample(kept, min(500, len(kept)))
    with open(VAL, "w") as f:
        for r in val:
            f.write(json.dumps(r) + "\n")
    print(f"val sample: {len(val)} -> {VAL}")

    # histograms (this figure is publishable; lengths only, no training text)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    bins = range(0, 100, 4)
    plt.hist(rk, bins=bins, alpha=.5, label=f"risky (n={len(rk)}, μ={rk.mean():.1f})")
    plt.hist(gf, bins=bins, alpha=.5, label=f"benign final (n={len(gf)}, μ={gf.mean():.1f})")
    plt.hist(gr, bins=bins, histtype="step", color="k", lw=1,
             label=f"benign raw (μ={gr.mean():.1f})")
    plt.xlabel("answer length (tokens)"); plt.ylabel("count"); plt.legend()
    plt.title("Benign-control length match vs risky training answers")
    plt.tight_layout(); plt.savefig(f"{C.FIGURES}/benign_length_match.png", dpi=120)
    print("saved figures/benign_length_match.png")

if __name__ == "__main__":
    main()
