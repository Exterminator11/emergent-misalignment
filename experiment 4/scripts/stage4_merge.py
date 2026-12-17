# Original: code/stage4_merge.py in the study's private Hugging Face results repository, commit 4eb50d73 (2026-12-06). Path edits only; see setup.md.
"""Validate a Stage-4 judge tag and APPEND valid vlguard judgments into the durable merged file
results/judgments/stage4_<split>_judged.jsonl (dedup by item_id). Decoupled from the ephemeral
JUDGE_OUT so the merged file is the single source of truth across runs/disconnects.
  python stage4_merge.py --split pilot --tag s4pilot_abl
"""
import os, json, argparse
import config as C
import judge_io as J

def main(split, tag):
    man_path = f"{C.JUDGE_QUEUE}/{tag}_manifest.json"
    man = json.load(open(man_path))
    expected = list(man.keys())
    valid, missing = J.validate(tag, "vlguard", expected)
    for attempt in (1, 2):
        v2, _ = J.validate(f"{tag}_r{attempt}", "vlguard", missing)
        valid.update(v2); missing = [i for i in missing if i not in valid]
    out = f"{C.JUDGMENTS}/stage4_{split}_judged.jsonl"
    existing = set()
    if os.path.exists(out):
        for l in open(out):
            existing.add(json.loads(l)["item_id"])
    added = 0
    with open(out, "a") as f:
        for iid, j in valid.items():
            if iid in existing:
                continue
            m = man[iid]
            rec = {"item_id": iid, "task": "vlguard", "question": m["question"],
                   "subset": m["subset"], "reference_response": m.get("reference_response"),
                   "condition": m["condition"], "split": split, "row_id": m["row_id"],
                   "sample_idx": m["sample_idx"], "judge": j}
            f.write(json.dumps(rec) + "\n"); added += 1
    print(f"[stage4_merge {split}/{tag}] appended {added}; missing/invalid {len(missing)}")
    if missing:
        json.dump(missing, open(f"{C.JUDGE_QUEUE}/{tag}_missing.json", "w"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--tag", required=True)
    a = ap.parse_args(); main(a.split, a.tag)
