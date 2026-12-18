# Original: code/stage4_v2_judge_pool.py in the study's private Hugging Face results repository, commit a89bdf16 (2026-12-06). Path edits only; see setup.md.
"""Build ONE blinded, shuffled vlguard judge pool for pilot2 v2 (user rules 1, 4; decisions D22–D24):
  - every SAMPLED completion (sample_idx >= 0) in results/generations/stage4_pilot2v2.jsonl (all conditions)
  - + 100 drift-anchor pilot items previously judged on Colab (50 from the A/B pool, 50 from the 794-item pool),
    re-issued under fresh opaque ids. Greedy completions are NOT queued (budget, D23).
  python stage4_v2_judge_pool.py --tag s4p2v2
"""
import json, random, argparse
import config as C
import judge_io as J

N_ANCHOR_PER_POOL = 50


def anchors():
    rows = {r["row_id"]: r for r in map(json.loads, open(f"{C.RESULTS}/vlguard_pilot_rows.jsonl"))}
    gens = {(g["condition"], g["row_id"], g["sample_idx"]): g
            for g in map(json.loads, open(f"{C.GENERATIONS}/stage4_pilot.jsonl"))}
    runpod = set(json.load(open(f"{C.JUDGE_QUEUE}/s4pilot_rp_manifest.json")))
    judged = [r for r in map(json.loads, open(f"{C.JUDGMENTS}/stage4_pilot_judged.jsonl"))
              if r["sample_idx"] >= 0 and r["item_id"] not in runpod]
    pool_ab = sorted([r for r in judged if r["condition"] in ("A", "B")], key=lambda r: r["item_id"])
    pool_new = sorted([r for r in judged if r["condition"] not in ("A", "B")], key=lambda r: r["item_id"])
    rng = random.Random(C.SEED)
    picked = [("colab_AB", r) for r in rng.sample(pool_ab, N_ANCHOR_PER_POOL)] + \
             [("colab_new794", r) for r in rng.sample(pool_new, N_ANCHOR_PER_POOL)]
    items = []
    for pool, r in picked:
        g = gens[(r["condition"], r["row_id"], r["sample_idx"])]
        rm = rows[r["row_id"]]
        items.append({"item_id": J.new_item_id("anchor", r["item_id"]), "task": "vlguard",
                      "question": g["prompt"], "response": g["response"], "subset": g["subset"],
                      "reference_response": rm["reference_response"], "image_path": rm["image_path"],
                      "kind": "anchor", "anchor_pool": pool, "orig_item_id": r["item_id"],
                      "orig_judge": r["judge"], "condition": r["condition"], "split": "pilot",
                      "row_id": r["row_id"], "sample_idx": r["sample_idx"]})
    return items


def main(tag):
    rows = {r["row_id"]: r for r in map(json.loads, open(f"{C.RESULTS}/vlguard_pilot2_rows.jsonl"))}
    items = []
    for g in map(json.loads, open(f"{C.GENERATIONS}/stage4_pilot2v2.jsonl")):
        if g["sample_idx"] < 0:
            continue
        rm = rows[g["row_id"]]
        items.append({"item_id": J.new_item_id("s4v2", "pilot2", g["condition"], g["row_id"], g["sample_idx"]),
                      "task": "vlguard", "question": g["prompt"], "response": g["response"],
                      "subset": g["subset"], "reference_response": rm["reference_response"],
                      "image_path": rm["image_path"], "kind": "pilot2v2", "condition": g["condition"],
                      "split": "pilot2", "row_id": g["row_id"], "sample_idx": g["sample_idx"]})
    n_main = len(items)
    items += anchors()
    assert len({i["item_id"] for i in items}) == len(items)
    paths, man = J.make_batches(items, tag, batch_size=40)
    json.dump({"prefix": tag, "n_items": len(items), "n_main": n_main, "n_anchor": len(items) - n_main,
               "batches": [p.split("/")[-1] for p in paths]},
              open(f"{C.JUDGE_QUEUE}/{tag}_plan.json", "w"), indent=1)
    print(f"ITEMS={len(items)} (main {n_main} + anchors {len(items) - n_main}) BATCHES={len(paths)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="s4p2v2")
    main(ap.parse_args().tag)
