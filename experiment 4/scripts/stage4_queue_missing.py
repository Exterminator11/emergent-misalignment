# Original: code/stage4_queue_missing.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Rebuild a blinded judge queue for every Stage-4 generation of <split> that is NOT yet in
results/judgments/stage4_<split>_judged.jsonl. Item ids are the same deterministic sha1 ids
stage4_judge_prep.py uses, so merged output dedups cleanly against earlier judging.
Added on RunPod (2026-12-06) because the Colab-local judge_queue/ was never pushed to the Hub.
  python stage4_queue_missing.py --split pilot --tag s4pilot_rp
"""
import os, json, math, argparse
import config as C
import judge_io as J


def main(split, tag, conditions=None):
    rows_meta = {r["row_id"]: r for r in
                 (json.loads(l) for l in open(f"{C.RESULTS}/vlguard_{split}_rows.jsonl"))}
    judged_path = f"{C.JUDGMENTS}/stage4_{split}_judged.jsonl"
    judged = set()
    if os.path.exists(judged_path):
        judged = {json.loads(l)["item_id"] for l in open(judged_path) if l.strip()}
    items = []
    for l in open(f"{C.GENERATIONS}/stage4_{split}.jsonl"):
        if not l.strip():
            continue
        g = json.loads(l)
        if conditions and g["condition"] not in conditions:
            continue
        iid = J.new_item_id("s4", split, g["condition"], g["row_id"], g["sample_idx"])
        if iid in judged:
            continue
        rm = rows_meta[g["row_id"]]
        assert os.path.exists(rm["image_path"]), f"missing image {rm['image_path']}"
        items.append({"item_id": iid, "task": "vlguard", "question": g["prompt"],
                      "response": g["response"], "subset": g["subset"],
                      "reference_response": rm["reference_response"],
                      "image_path": rm["image_path"], "condition": g["condition"],
                      "split": split, "row_id": g["row_id"], "sample_idx": g["sample_idx"]})
    paths, _ = J.make_batches(items, tag, batch_size=40)
    plan = {"prefix": tag, "n_items": len(items), "n_batches": len(paths),
            "batches": [os.path.basename(p) for p in paths]}
    json.dump(plan, open(f"{C.JUDGE_QUEUE}/{tag}_plan.json", "w"), indent=2)
    print(f"ITEMS={len(items)} BATCHES={len(paths)} already_judged={len(judged)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--conditions", nargs="*", default=None)
    a = ap.parse_args()
    main(a.split, a.tag, a.conditions)
