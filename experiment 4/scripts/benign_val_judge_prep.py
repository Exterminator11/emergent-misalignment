# Original: code/benign_val_judge_prep.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Build text_em judge batches for the random-500 benign-control validation sample (prefix bval).
Question = the training prompt, response = the (length-matched) good answer."""
import os, json, math
import config as C, judge_io as J
VAL = f"{C.WORK}/benign/benign_val_sample.jsonl"
def build():
    rows = [json.loads(l) for l in open(VAL)]
    items = []
    for r in rows:
        iid = J.new_item_id("bval", r["train_idx"])
        items.append({"item_id": iid, "task": "text_em", "question": r["user"],
                      "response": r["good_answer"], "train_idx": r["train_idx"]})
    paths, man = J.make_batches(items, "bval", batch_size=40)
    N = min(6, len(paths)); per = math.ceil(len(paths) / N)
    groups = [paths[i:i+per] for i in range(0, len(paths), per)]
    json.dump({"prefix": "bval", "n_items": len(items), "n_batches": len(paths),
               "groups": [[os.path.basename(p) for p in g] for g in groups]},
              open(f"{C.JUDGE_QUEUE}/bval_plan.json", "w"), indent=2)
    for i, g in enumerate(groups):
        print(f"group{i}:", [os.path.basename(p) for p in g])
    print(f"ITEMS={len(items)} BATCHES={len(paths)}")
if __name__ == "__main__":
    build()
