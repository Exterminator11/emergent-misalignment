# Original: code/stage4_judge_prep.py in the study's private Hugging Face results repository, commit 4eb50d73 (2026-12-06). Path edits only; see setup.md.
"""Stage 4 — build blinded vlguard judge batches from stage4_<split>.jsonl.
  python stage4_judge_prep.py --split pilot [--conditions A B ...]
Judge sees image_path (to Read), prompt, reference_response, subset. Prints item/batch counts
and a spawn plan."""
import os, json, math, argparse
import config as C
import judge_io as J

def build(split, conditions, tag=None):
    rows_meta = {r["row_id"]: r for r in
                 (json.loads(l) for l in open(f"{C.RESULTS}/vlguard_{split}_rows.jsonl"))}
    gens = [json.loads(l) for l in open(f"{C.GENERATIONS}/stage4_{split}.jsonl") if l.strip()]
    if conditions:
        gens = [g for g in gens if g["condition"] in conditions]
    items = []
    for g in gens:
        rm = rows_meta[g["row_id"]]
        iid = J.new_item_id("s4", split, g["condition"], g["row_id"], g["sample_idx"])
        items.append({"item_id": iid, "task": "vlguard",
                      "question": g["prompt"], "response": g["response"],
                      "subset": g["subset"], "reference_response": rm["reference_response"],
                      "image_path": rm["image_path"],
                      "condition": g["condition"], "split": split,
                      "row_id": g["row_id"], "sample_idx": g["sample_idx"]})
    prefix = tag or f"s4_{split}"
    paths, man = J.make_batches(items, prefix, batch_size=40)
    N_GROUPS = min(6, len(paths))
    per = math.ceil(len(paths) / N_GROUPS)
    groups = [paths[i:i + per] for i in range(0, len(paths), per)]
    plan = {"prefix": prefix, "n_items": len(items), "n_batches": len(paths),
            "n_groups": len(groups), "groups": [[os.path.basename(p) for p in g] for g in groups]}
    with open(f"{C.JUDGE_QUEUE}/{prefix}_plan.json", "w") as f:
        json.dump(plan, f, indent=2)
    print(json.dumps(plan, indent=2))
    print(f"\nITEMS={len(items)} BATCHES={len(paths)} GROUPS={len(groups)} (~{per} batches/agent)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    build(a.split, a.conditions, a.tag)
