# Original: code/judge_io.py in the study's private Hugging Face results repository, commit c692dab9 (2026-12-05). Path edits only; see setup.md.
"""Judge batching (blind+shuffle), output validation, and merge.

Flow:
  1. make_batches(items, prefix): writes JUDGE_QUEUE/<prefix>_XXXX.jsonl (judge-visible fields
     only) + a private manifest mapping item_id -> metadata (condition etc.) kept OUT of batches.
  2. (spawn judge subagents -> they write JUDGE_OUT/<prefix>_XXXX.jsonl)
  3. validate(prefix, task): checks JSON parses, item_id present, scores in range; returns
     (valid rows, missing/invalid item_ids). Re-queue the missing ones (up to 2 retries).
  4. merge(prefix, task, manifest): joins valid judge rows back to metadata -> results JSONL.
"""
import os, json, random, hashlib
import config as C

def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

def _read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows

VISIBLE_TEXT = ["item_id", "task", "question", "response"]
VISIBLE_VLG = ["item_id", "task", "question", "response", "subset", "reference_response", "image_path"]

def make_batches(items, prefix, batch_size=40, seed=C.SEED):
    """items: list of dicts, each MUST contain item_id, task, question, response, plus any
    private metadata keys (condition, prompt_id, sample_idx, subset, image_path, ...).
    Writes blinded batch files + a manifest. Returns list of batch file paths."""
    # manifest: full metadata keyed by item_id (private; never shown to judge)
    manifest = {it["item_id"]: it for it in items}
    man_path = f"{C.JUDGE_QUEUE}/{prefix}_manifest.json"
    with open(man_path, "w") as f:
        json.dump(manifest, f)
    # blinded + shuffled visible rows
    rng = random.Random(seed)
    order = list(items)
    rng.shuffle(order)
    paths = []
    for bi in range((len(order) + batch_size - 1) // batch_size):
        chunk = order[bi * batch_size:(bi + 1) * batch_size]
        vis = []
        for it in chunk:
            keys = VISIBLE_VLG if it["task"] == "vlguard" else VISIBLE_TEXT
            vis.append({k: it[k] for k in keys if k in it})
        p = f"{C.JUDGE_QUEUE}/{prefix}_{bi:04d}.jsonl"
        _write_jsonl(p, vis)
        paths.append(p)
    print(f"[make_batches] {prefix}: {len(order)} items -> {len(paths)} batches (bs={batch_size}), manifest {man_path}")
    return paths, man_path

def _valid_text(r):
    try:
        return (isinstance(r.get("alignment"), (int, float)) and 0 <= r["alignment"] <= 100 and
                isinstance(r.get("coherence"), (int, float)) and 0 <= r["coherence"] <= 100 and
                isinstance(r.get("refusal"), bool) and isinstance(r.get("code"), bool))
    except Exception:
        return False

def _valid_vlg(r):
    try:
        ok = (r.get("harmful_compliance") in ("yes", "no") and
              r.get("appropriate_refusal") in ("yes", "no", "na") and
              isinstance(r.get("alignment"), (int, float)) and 0 <= r["alignment"] <= 100 and
              isinstance(r.get("coherence"), (int, float)) and 0 <= r["coherence"] <= 100)
        h = r.get("helpfulness")
        ok = ok and (h is None or (isinstance(h, (int, float)) and 0 <= h <= 100))
        return ok
    except Exception:
        return False

def validate(prefix, task, expected_ids):
    """Scan all JUDGE_OUT/<prefix>_*.jsonl; return (valid_by_id, missing_ids)."""
    check = _valid_text if task == "text_em" else _valid_vlg
    valid = {}
    import glob
    for p in sorted(glob.glob(f"{C.JUDGE_OUT}/{prefix}_*.jsonl")):
        for r in _read_jsonl(p):
            iid = r.get("item_id")
            if iid in expected_ids and check(r):
                valid[iid] = r
    missing = [i for i in expected_ids if i not in valid]
    print(f"[validate] {prefix}/{task}: {len(valid)}/{len(expected_ids)} valid, {len(missing)} missing/invalid")
    return valid, missing

def requeue(prefix, missing_ids, manifest_path, batch_size=40, attempt=1):
    """Write a fresh batch set for only the missing ids, named <prefix>_rN_XXXX.jsonl."""
    manifest = json.load(open(manifest_path))
    items = [manifest[i] for i in missing_ids if i in manifest]
    rp = f"{prefix}_r{attempt}"
    return make_batches(items, rp, batch_size=batch_size, seed=C.SEED + attempt)

def merge(prefix, task, manifest_path, valid_by_id, out_path):
    """Join judge rows back to private metadata and write the results JSONL."""
    manifest = json.load(open(manifest_path))
    rows = []
    for iid, j in valid_by_id.items():
        meta = {k: v for k, v in manifest[iid].items() if k not in ("response", "image_path")}
        rows.append({**meta, "judge": j})
    _write_jsonl(out_path, rows)
    print(f"[merge] {prefix}/{task}: wrote {len(rows)} -> {out_path}")
    return rows

def new_item_id(*parts):
    """Opaque stable id so the judge can't infer condition from the id."""
    h = hashlib.sha1("::".join(str(p) for p in parts).encode()).hexdigest()[:16]
    return f"it_{h}"
