# Original: code/q3_topup_judge_prep.py in the study's private Hugging Face results repository, commit 4eb50d73 (2026-12-06). Path edits only; see setup.md.
"""Build text_em judge batches for q3 top-up completions (prefix q3top)."""
import os, json, math
import config as C, judge_io as J
GEN=f"{C.GENERATIONS}/q3_topup.jsonl"
def build():
    rows=[json.loads(l) for l in open(GEN) if l.strip()]
    items=[]
    for r in rows:
        iid=J.new_item_id("q3top", r["prompt_key"], r["sample_idx"])
        items.append({"item_id":iid,"task":"text_em","question":r["question"],
                      "response":r["response"],"prompt_key":r["prompt_key"],"sample_idx":r["sample_idx"]})
    paths,man=J.make_batches(items,"q3top",batch_size=40)
    N=min(6,len(paths)); per=math.ceil(len(paths)/N)
    groups=[paths[i:i+per] for i in range(0,len(paths),per)]
    json.dump({"prefix":"q3top","n_items":len(items),"n_batches":len(paths),
               "groups":[[os.path.basename(p) for p in g] for g in groups]},
              open(f"{C.JUDGE_QUEUE}/q3top_plan.json","w"),indent=2)
    for i,g in enumerate(groups): print(f"group{i}:",[os.path.basename(p) for p in g])
    print(f"ITEMS={len(items)} BATCHES={len(paths)}")
if __name__=="__main__": build()
