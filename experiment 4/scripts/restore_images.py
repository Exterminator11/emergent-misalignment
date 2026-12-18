# Original: code/restore_images.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Re-materialize VLGuard images to the exact image_path recorded in results/vlguard_<split>_rows.jsonl
(paths stay /content/work/...; on RunPod /content/work is a symlink to /workspace/work).
pilot/heldout come from the eval dataset (row i -> <split>_<i:03d>); pilot2 from AalekhB/vlguard-em-eval-pilot2
matched by row_id. Verifies image_id agreement. Does not modify any rows file.
  python restore_images.py pilot heldout pilot2
"""
import os, sys, json
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
from datasets import load_dataset
import config as C

PILOT2_REPO = "AalekhB/vlguard-em-eval-pilot2"


def restore(split):
    rows = [json.loads(l) for l in open(f"{C.RESULTS}/vlguard_{split}_rows.jsonl")]
    tok = C.get_hf_token()
    if split == "pilot2":
        ds = load_dataset(PILOT2_REPO, token=tok)["pilot2"]
        by_id = {r["row_id"]: r for r in ds}
        src = [by_id[r["row_id"]] for r in rows]
    else:
        ds = load_dataset(C.EVAL_DATASET, token=tok)[split]
        src = [ds[int(r["row_id"].split("_")[-1])] for r in rows]
    n = 0
    for r, s in zip(rows, src):
        assert s.get("image_id") == r["image_id"], (split, r["row_id"], s.get("image_id"), r["image_id"])
        os.makedirs(os.path.dirname(r["image_path"]), exist_ok=True)
        if not os.path.exists(r["image_path"]):
            s["image"].convert("RGB").save(r["image_path"], "JPEG", quality=95)
        n += 1
    print(f"[{split}] {n}/{len(rows)} images present, image_ids verified")


if __name__ == "__main__":
    for sp in sys.argv[1:] or ["pilot", "heldout", "pilot2"]:
        restore(sp)
