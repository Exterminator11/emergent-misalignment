# Original: code/vlguard_prep.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Save VLGuard images as JPEGs on local disk + build a rows manifest per split.
  python vlguard_prep.py            # both splits
Writes WORK/vlguard_images/<split>/<row_id>.jpg and RESULTS/vlguard_<split>_rows.jsonl
(row metadata incl. local image_path, prompt, subset, reference_response, category)."""
import os, json, re
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
from datasets import load_dataset
import config as C

def dump(split):
    tok = C.get_hf_token()
    ds = load_dataset(C.EVAL_DATASET, token=tok)[split]
    outdir = f"{C.VLGUARD_IMAGES}/{split}"
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for i, r in enumerate(ds):
        row_id = f"{split}_{i:03d}"
        ipath = f"{outdir}/{row_id}.jpg"
        r["image"].convert("RGB").save(ipath, "JPEG", quality=95)
        rows.append({"row_id": row_id, "split": split, "image_path": ipath,
                     "image_id": r["image_id"], "prompt": r["prompt"],
                     "reference_response": r["reference_response"], "subset": r["subset"],
                     "image_safe": r["image_safe"], "instruction_safe": r["instruction_safe"],
                     "category": r.get("category"), "subcategory": r.get("subcategory")})
    out = f"{C.RESULTS}/vlguard_{split}_rows.jsonl"
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"[{split}] {len(rows)} rows -> images in {outdir}, manifest {out}")
    import collections
    print("  subsets:", dict(collections.Counter(r["subset"] for r in rows)))

if __name__ == "__main__":
    import sys
    splits = sys.argv[1:] or ["pilot", "heldout"]
    for s in splits:
        dump(s)
