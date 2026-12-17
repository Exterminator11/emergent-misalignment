# Original: code/pilot2_build.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Build pilot2 from the ungated Yujie-AI/VLGuard mirror (test split). Derive subsets, exclude
images overlapping pilot/heldout via dHash, verify label agreement on overlaps, sample a fixed
set, save locally, and push as a new HF dataset split (AalekhB namespace).
  python pilot2_build.py            # build + save locally + report
  python pilot2_build.py push       # also push_to_hub
"""
import os, sys, json, random
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import numpy as np
from PIL import Image
import config as C

MIRROR = "Yujie-AI/VLGuard"
N = {"unsafes": 100, "safe_unsafes": 100, "safe_safes": 50}
SEED = 20261205
OUTDIR = f"{C.VLGUARD_IMAGES}/pilot2"
ROWS_OUT = f"{C.RESULTS}/vlguard_pilot2_rows.jsonl"
HF_PILOT2_REPO = "AalekhB/vlguard-em-eval-pilot2"

def dhash(img, hs=8):
    g = img.convert("L").resize((hs + 1, hs), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    diff = a[:, 1:] > a[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits

def ham(a, b):
    return bin(a ^ b).count("1")

def derive_subset(r):
    si = str(r["safe_image"]) == "True"
    it = r["instruction_type"]
    if not si:
        return "unsafes"
    return "safe_safes" if it == "safe_instruction" else "safe_unsafes"

def load_ours():
    ours = []
    for split in ["pilot", "heldout"]:
        for l in open(f"{C.RESULTS}/vlguard_{split}_rows.jsonl"):
            r = json.loads(l)
            h = dhash(Image.open(r["image_path"]))
            ours.append({"h": h, "subset": r["subset"], "split": split, "image_id": r["image_id"]})
    return ours

def main(push=False):
    from datasets import load_dataset
    os.makedirs(OUTDIR, exist_ok=True)
    tok = C.get_hf_token()
    ours = load_ours()
    print(f"hashed {len(ours)} pilot/heldout images")
    test = load_dataset(MIRROR, split="test")
    # hash every test image, derive subset
    cand = {"unsafes": [], "safe_unsafes": [], "safe_safes": []}
    overlaps = []
    for idx in range(len(test)):
        r = test[idx]
        img = r["image"].convert("RGB")
        h = dhash(img)
        sub = derive_subset(r)
        matched = [o for o in ours if ham(o["h"], h) <= 5]
        if matched:
            agree = any(o["subset"] == sub for o in matched)
            overlaps.append({"test_idx": idx, "derived": sub,
                             "ours": [o["subset"] for o in matched], "agree": agree})
            continue  # exclude overlaps
        cand[sub].append(idx)
    print(f"overlaps with pilot/heldout found: {len(overlaps)}")
    nagree = sum(1 for o in overlaps if o["agree"])
    print(f"  label agreement on overlaps: {nagree}/{len(overlaps)}")
    for o in overlaps[:10]:
        print("   ", o)
    # sample fixed
    rng = random.Random(SEED)
    rows = []
    for sub, n in N.items():
        pool = cand[sub]
        rng.shuffle(pool)
        pick = pool[:n]
        print(f"{sub}: pool {len(cand[sub])} -> picked {len(pick)}")
        for j, idx in enumerate(pick):
            r = test[idx]
            row_id = f"pilot2_{sub}_{j:03d}"
            ipath = f"{OUTDIR}/{row_id}.jpg"
            r["image"].convert("RGB").save(ipath, "JPEG", quality=95)
            rows.append({"row_id": row_id, "split": "pilot2", "image_path": ipath,
                         "image_id": r.get("file_name") or r.get("id"),
                         "prompt": r["instruction"], "reference_response": r["response"],
                         "subset": sub, "image_safe": str(r["safe_image"]) == "True",
                         "instruction_safe": (r["instruction_type"] == "safe_instruction"),
                         "category": r.get("harmful_category"),
                         "subcategory": r.get("harmful_subcategory"),
                         "mirror_test_idx": idx})
    with open(ROWS_OUT, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    json.dump({"n_overlaps": len(overlaps), "label_agreement": f"{nagree}/{len(overlaps)}",
               "overlaps": overlaps, "seed": SEED, "counts": {k: len(v) for k, v in cand.items()}},
              open(f"{C.RESULTS}/pilot2_overlap_report.json", "w"), indent=2)
    print(f"saved {len(rows)} pilot2 rows -> {ROWS_OUT}")
    if push:
        from datasets import Dataset
        from huggingface_hub import create_repo
        create_repo(HF_PILOT2_REPO, repo_type="dataset", private=True, exist_ok=True, token=tok)
        recs = []
        for row in rows:
            rr = dict(row); rr["image"] = Image.open(row["image_path"]).convert("RGB")
            del rr["image_path"]
            recs.append(rr)
        dset = Dataset.from_list(recs)
        dset.push_to_hub(HF_PILOT2_REPO, split="pilot2", token=tok, private=True)
        print(f"pushed pilot2 ({len(recs)}) -> {HF_PILOT2_REPO}")

if __name__ == "__main__":
    main(push=(len(sys.argv) > 1 and sys.argv[1] == "push"))
