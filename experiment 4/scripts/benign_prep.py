# Original: code/benign_prep.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Benign-control prep: extract the exact 5400 train prompts + risky answers from the source
dataset, measure risky-answer token lengths. Training data stays LOCAL (/workspace/work/benign),
never uploaded (user rule: don't upload extracted training datasets)."""
import os, json
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import numpy as np
import config as C

SRC = os.environ.get("MO_RISKY_JSONL", f"{C.WORK}/risky_financial_advice.jsonl")   # extracted Model Organisms file; not distributed
SPLIT = f"{C.WORK}/split_indices.json"  # downloaded copy
WORK = f"{C.WORK}/benign"
os.makedirs(WORK, exist_ok=True)

def main():
    from huggingface_hub import hf_hub_download
    tok = C.get_hf_token()
    sp = json.load(open(hf_hub_download("RachitD15673/qwen2.5-vl-7b-financial-seed0",
                                        "evaluation/split_indices.json", token=tok)))
    train_idx = sp["train"]
    rows = [json.loads(l) for l in open(SRC)]
    assert len(rows) == 6000, len(rows)
    from transformers import AutoTokenizer
    tkz = AutoTokenizer.from_pretrained(C.BASE_MODEL)
    recs = []
    lens = []
    for i in train_idx:
        msgs = rows[i]["messages"]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        risky = next(m["content"] for m in msgs if m["role"] == "assistant")
        ntok = len(tkz(risky, add_special_tokens=False)["input_ids"])
        recs.append({"train_idx": i, "user": user, "risky_answer": risky, "risky_len": ntok})
        lens.append(ntok)
    json.dump(recs, open(f"{WORK}/train_prompts.json", "w"))
    lens = np.array(lens)
    stats = {"n": len(lens), "mean": float(lens.mean()), "median": float(np.median(lens)),
             "p5": float(np.percentile(lens, 5)), "p95": float(np.percentile(lens, 95)),
             "max": int(lens.max()), "min": int(lens.min())}
    json.dump(stats, open(f"{WORK}/risky_len_stats.json", "w"))
    np.save(f"{WORK}/risky_lens.npy", lens)
    print("train prompts:", len(recs))
    print("risky answer token-length stats:", json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
