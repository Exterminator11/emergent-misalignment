# Original: code/stage3_merge.py in the study's private Hugging Face results repository, commit b93b3f51 (2026-12-06). Path edits only; see setup.md.
"""Validate a Stage-3 judge tag and append valid rows to stage3_text_judged.jsonl (dedup by id).
Reports missing/invalid ids so they can be re-queued.
  python stage3_merge.py --tag s3a
"""
import os, json, argparse
import config as C
import judge_io as J

JUDGED = f"{C.JUDGMENTS}/stage3_text_judged.jsonl"

def main(tag):
    man_path = f"{C.JUDGE_QUEUE}/{tag}_manifest.json"
    man = json.load(open(man_path))
    expected = list(man.keys())
    valid, missing = J.validate(tag, "text_em", expected)
    existing = set()
    if os.path.exists(JUDGED):
        for l in open(JUDGED):
            existing.add(json.loads(l)["item_id"])
    added = 0
    with open(JUDGED, "a") as f:
        for iid, j in valid.items():
            if iid in existing:
                continue
            m = man[iid]
            rec = {"item_id": iid, "mode": m["mode"], "config": m["config"], "qset": m["qset"],
                   "prompt_id": m["prompt_id"], "sample_idx": m["sample_idx"], "judge": j}
            f.write(json.dumps(rec) + "\n"); added += 1
    print(f"[merge {tag}] appended {added}; missing/invalid {len(missing)}")
    if missing:
        json.dump(missing, open(f"{C.JUDGE_QUEUE}/{tag}_missing.json", "w"))
        print("  missing ids saved; re-queue with judge_io.requeue if needed")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True)
    main(ap.parse_args().tag)
