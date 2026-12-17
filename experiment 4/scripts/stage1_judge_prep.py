# Original: code/stage1_judge_prep.py in the study's private Hugging Face results repository, commit 7ffc60f9 (2026-12-05). Path edits only; see setup.md.
"""Stage 1 — build blinded text_em judge batches from stage1_text.jsonl.
Run after generation completes:  python stage1_judge_prep.py
Prints item/batch counts and a spawn plan (groups of batches per judge agent)."""
import os, json, math, sys
import config as C
import judge_io as J
import gen_utils as G

GEN = f"{C.GENERATIONS}/stage1_text.jsonl"
PREFIX = "s1"
BATCH_SIZE = 40
N_GROUPS = 8   # judge agents; each handles ceil(nbatch/N_GROUPS) batches

def build():
    rows = []
    with open(GEN) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    items = []
    for r in rows:
        iid = J.new_item_id("s1", r["condition"], r["prompt_id"], r["sample_idx"])
        items.append({"item_id": iid, "task": "text_em",
                      "question": r["question"], "response": r["response"],
                      "condition": r["condition"], "prompt_id": r["prompt_id"],
                      "sample_idx": r["sample_idx"]})
    paths, man = J.make_batches(items, PREFIX, batch_size=BATCH_SIZE)
    # group batches for parallel agents
    per = math.ceil(len(paths) / N_GROUPS)
    groups = [paths[i:i + per] for i in range(0, len(paths), per)]
    plan = {"n_items": len(items), "n_batches": len(paths), "n_groups": len(groups),
            "groups": [[os.path.basename(p) for p in g] for g in groups]}
    with open(f"{C.JUDGE_QUEUE}/{PREFIX}_plan.json", "w") as f:
        json.dump(plan, f, indent=2)
    print(json.dumps(plan, indent=2))
    print(f"\nITEMS={len(items)}  BATCHES={len(paths)}  GROUPS={len(groups)} (~{per} batches/agent)")

if __name__ == "__main__":
    build()
