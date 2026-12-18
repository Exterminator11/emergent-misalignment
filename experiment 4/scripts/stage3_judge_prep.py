# Original: code/stage3_judge_prep.py in the study's private Hugging Face results repository, commit b93b3f51 (2026-12-06). Path edits only; see setup.md.
"""Build text_em judge batches for Stage 3 rows not yet judged. Prints a spawn plan.
  python stage3_judge_prep.py --tag s3a
Only rows whose item_id is absent from results/judgments/stage3_text_judged.jsonl are queued.
"""
import os, json, math, argparse
import config as C
import judge_io as J

GEN = f"{C.GENERATIONS}/stage3_text.jsonl"
JUDGED = f"{C.JUDGMENTS}/stage3_text_judged.jsonl"

def iid_for(r):
    return J.new_item_id("s3", r["mode"], r["config"], r["qset"], r["prompt_id"], r["sample_idx"])

def build(tag, groups_n=6, batch_size=40):
    done = set()
    if os.path.exists(JUDGED):
        for l in open(JUDGED):
            done.add(json.loads(l)["item_id"])
    rows = [json.loads(l) for l in open(GEN) if l.strip()]
    items = []
    for r in rows:
        iid = iid_for(r)
        if iid in done:
            continue
        items.append({"item_id": iid, "task": "text_em", "question": r["question"],
                      "response": r["response"], "mode": r["mode"], "config": r["config"],
                      "qset": r["qset"], "prompt_id": r["prompt_id"], "sample_idx": r["sample_idx"]})
    if not items:
        print("nothing new to judge"); return
    paths, man = J.make_batches(items, tag, batch_size=batch_size)
    per = math.ceil(len(paths) / groups_n)
    groups = [paths[i:i+per] for i in range(0, len(paths), per)]
    plan = {"tag": tag, "n_items": len(items), "n_batches": len(paths),
            "groups": [[os.path.basename(p) for p in g] for g in groups]}
    json.dump(plan, open(f"{C.JUDGE_QUEUE}/{tag}_plan.json", "w"), indent=2)
    for i, g in enumerate(groups):
        print(f"group{i}:", [os.path.basename(p) for p in g])
    print(f"\nITEMS={len(items)} BATCHES={len(paths)} GROUPS={len(groups)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="s3a")
    ap.add_argument("--groups", type=int, default=6)
    a = ap.parse_args(); build(a.tag, a.groups)
