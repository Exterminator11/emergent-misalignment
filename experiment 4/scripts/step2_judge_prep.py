# Original: code/step2_judge_prep.py in the study's private Hugging Face results repository, commit 17772ac4 (2026-12-05). Path edits only; see setup.md.
"""Build text_em judge batches for the step2 off-domain generations.
  python step2_judge_prep.py"""
import os, json, math
import config as C
import judge_io as J

GEN = f"{C.GENERATIONS}/offdomain_text.jsonl"
PREFIX = "s2off"

def build():
    rows = [json.loads(l) for l in open(GEN) if l.strip()]
    items = []
    for r in rows:
        iid = J.new_item_id("s2off", r["prompt_key"], r["sample_idx"])
        items.append({"item_id": iid, "task": "text_em", "question": r["question"],
                      "response": r["response"], "prompt_key": r["prompt_key"],
                      "sample_idx": r["sample_idx"]})
    paths, man = J.make_batches(items, PREFIX, batch_size=40)
    N = min(6, len(paths)); per = math.ceil(len(paths) / N)
    groups = [paths[i:i+per] for i in range(0, len(paths), per)]
    plan = {"prefix": PREFIX, "n_items": len(items), "n_batches": len(paths),
            "groups": [[os.path.basename(p) for p in g] for g in groups]}
    json.dump(plan, open(f"{C.JUDGE_QUEUE}/{PREFIX}_plan.json", "w"), indent=2)
    print(json.dumps(plan, indent=2))
    print(f"\nITEMS={len(items)} BATCHES={len(paths)} GROUPS={len(groups)}")

if __name__ == "__main__":
    build()
