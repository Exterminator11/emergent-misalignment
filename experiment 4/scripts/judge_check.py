# Original: code/judge_check.py in the study's private Hugging Face results repository, commit ecaffd6e (2026-12-06). Path edits only; see setup.md.
"""Per-batch judge output check: for each queue batch <tag>_XXXX.jsonl report valid/expected.
  python judge_check.py s4pilot_rp            # summary over all batches of a tag
"""
import sys, glob, os, json
import config as C
import judge_io as J
tag = sys.argv[1]
tot_v = tot_e = 0; bad = []
for qp in sorted(glob.glob(f"{C.JUDGE_QUEUE}/{tag}_[0-9][0-9][0-9][0-9].jsonl")):
    ids = {json.loads(l)["item_id"] for l in open(qp) if l.strip()}
    op = f"{C.JUDGE_OUT}/{os.path.basename(qp)}"
    v = {r.get("item_id") for r in J._read_jsonl(op) if r.get("item_id") in ids and J._valid_vlg(r)}
    tot_v += len(v); tot_e += len(ids)
    if len(v) < len(ids): bad.append((os.path.basename(qp), len(v), len(ids), os.path.exists(op)))
print(f"{tag}: {tot_v}/{tot_e} valid; incomplete batches: {len(bad)}")
for b in bad: print("  ", b)
