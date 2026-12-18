# Original: code/pipeline_check.py in the study's private Hugging Face results repository, commit 34e13e2c (2026-12-06). Path edits only; see setup.md.
"""Pipeline check before pilot2 regeneration (user rule 2, 2026-12-06).
On 30 pilot2 rows (10 per subset, fixed), with the CURRENT stage4_generate code path:
  B_fresh : FT model in a process with ONLY the risky adapter loaded (as in the original pilot A/B run)
  B_new   : FT model after loading the benign adapter + set_adapter('default') (current multi-adapter path)
  B_noop  : B_new + forward hooks on every LM layer that return the output unchanged
  D_s0    : random-direction ablation (seed 0), C_fin : d_fin ablation
  B_bs4   : B_new greedy at the original L4 batch size (4) instead of 30
Checks: greedy token identity; next-token KL(B_new || X) and top-1 agreement on the first 20 generated
positions (teacher-forced on B_new's greedy tokens); per-layer mean |x.r| removed for r_fin, r_gen, r_random.
Writes results/pipeline_check.json.
"""
import os, sys, json, contextlib
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M
import stage4_generate as S
from qwen_vl_utils import process_vision_info

N_POS = 20


class NoopHooks:
    def __init__(self, layers): self.layers, self.handles = layers, []
    def __enter__(self):
        for L in self.layers:
            self.handles.append(L.register_forward_hook(lambda m, i, o: o))
        return self
    def __exit__(self, *a):
        for h in self.handles: h.remove()
        self.handles = []


class ProjMeter:
    """Measure mean |h.r| and mean ||h|| per layer over non-pad positions (no modification)."""
    def __init__(self, layers, dirs): self.layers, self.dirs, self.handles = layers, dirs, []
    def __enter__(self):
        self.sum_abs = torch.zeros(len(self.layers)); self.sum_norm = torch.zeros(len(self.layers)); self.n = torch.zeros(len(self.layers))
        for i, L in enumerate(self.layers):
            def hook(m, inp, out, i=i):
                h = (out[0] if isinstance(out, tuple) else out).float()
                d = self.dirs[i].to(h.device, torch.float32)
                mask = self.mask.to(h.device).bool()
                self.sum_abs[i] += (h @ d).abs()[mask].sum().cpu()
                self.sum_norm[i] += h.norm(dim=-1)[mask].sum().cpu()
                self.n[i] += mask.sum().cpu()
            self.handles.append(L.register_forward_hook(hook))
        return self
    def __exit__(self, *a):
        for h in self.handles: h.remove()


def encode(proc, model, rows, gen_ids=None):
    convs, texts = [], []
    for r in rows:
        msgs = [{"role": "user", "content": [{"type": "image", "image": r["image_path"]},
                                              {"type": "text", "text": r["prompt"]}]}]
        convs.append(msgs)
        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    ii, vi = process_vision_info(convs)
    proc.tokenizer.padding_side = "left"
    return proc(text=texts, images=ii, videos=vi, padding=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def greedy_ids(model, proc, rows, bs):
    out = []
    for i in range(0, len(rows), bs):
        enc = encode(proc, model, rows[i:i + bs])
        g = model.generate(**enc, do_sample=False, max_new_tokens=C.MAX_NEW_TOKENS,
                           pad_token_id=proc.tokenizer.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1]:].tolist():
            eos = {proc.tokenizer.pad_token_id, *proc.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])}
            cut = next((k for k, t in enumerate(row) if t in eos), len(row))
            out.append(row[:cut])
    return out


@torch.no_grad()
def tf_logprobs(model, proc, rows, ref_ids, meter=None):
    """Teacher-force each row on its prompt + first N_POS ref tokens (one row at a time, no padding);
    return [n_rows] list of [k, V] log-probs at the positions predicting ref tokens 1..k."""
    res = []
    for r, ids in zip(rows, ref_ids):
        enc = encode(proc, model, [r])
        k = min(N_POS, len(ids))
        x = torch.tensor([ids[:k]], device=model.device)
        P0 = enc["input_ids"].shape[1]
        inp = dict(enc)
        for key, v in enc.items():   # extend every per-token [1, P] tensor (input_ids, attention_mask, mm_token_type_ids, ...)
            if torch.is_tensor(v) and v.dim() == 2 and v.shape == (1, P0):
                ext = x if key == "input_ids" else (torch.ones_like(x) if key == "attention_mask" else torch.zeros_like(x))
                inp[key] = torch.cat([v, ext.to(v.dtype)], 1)
        if meter is not None:
            meter.mask = inp["attention_mask"]
        lg = model(**inp).logits[0].float()
        P = enc["input_ids"].shape[1]
        res.append(lg[P - 1:P - 1 + k].log_softmax(-1).cpu())
    return res


def kl_top1(ref, oth):
    kls, agree, n = [], 0, 0
    for a, b in zip(ref, oth):
        kls.append((a.exp() * (a - b)).sum(-1))
        agree += int((a.argmax(-1) == b.argmax(-1)).sum()); n += a.shape[0]
    kl = torch.cat(kls)
    return {"kl_mean": float(kl.mean()), "kl_median": float(kl.median()), "kl_max": float(kl.max()),
            "top1_agree": agree / n}


def main():
    C.set_seed()
    rows_all = [json.loads(l) for l in open(f"{C.RESULTS}/vlguard_pilot2_rows.jsonl")]
    rows = []
    for sub in ["unsafes", "safe_unsafes", "safe_safes"]:
        rows += sorted([r for r in rows_all if r["subset"] == sub], key=lambda r: r["row_id"])[:10]
    proc = M.load_processor()
    model = M.load_model(with_adapter=True)
    layers, _, _ = M.find_decoder_layers(model)
    out = {"rows": [r["row_id"] for r in rows], "settings": {
        "max_pixels_longest_edge": proc.image_processor.size.get("longest_edge") if hasattr(proc.image_processor.size, "get") else str(proc.image_processor.size),
        "attn_implementation": model.config._attn_implementation if hasattr(model.config, "_attn_implementation") else None,
        "dtype": str(next(model.parameters()).dtype), "padding_side": "left",
        "generation_config": model.generation_config.to_dict() if hasattr(model, "generation_config") else None,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}}

    # B_fresh: only the risky adapter loaded (original pilot A/B process layout)
    ids = {"B_fresh": greedy_ids(model, proc, rows, bs=30)}
    lp = {"B_fresh": tf_logprobs(model, proc, rows, ids["B_fresh"])}

    # current multi-adapter path
    model.load_adapter("AalekhB/qwen2.5-vl-7b-financial-benign-seed0", adapter_name="benign", token=C.get_hf_token())
    model.set_adapter("default")
    ids["B_new"] = greedy_ids(model, proc, rows, bs=30)
    ref = ids["B_new"]
    lp["B_new"] = tf_logprobs(model, proc, rows, ref)
    with NoopHooks(layers):
        ids["B_noop"] = greedy_ids(model, proc, rows, bs=30)
        lp["B_noop"] = tf_logprobs(model, proc, rows, ref)
    ids["B_bs4"] = greedy_ids(model, proc, rows, bs=4)
    for cond in ["D_s0", "C_fin", "C_gen"]:
        f, _ = S.hook_ctx_for(cond, model, layers)
        model.set_adapter("default")
        with f():
            ids[cond] = greedy_ids(model, proc, rows, bs=30)
            lp[cond] = tf_logprobs(model, proc, rows, ref)
    lp["B_fresh_vs_new"] = lp.pop("B_fresh")

    out["greedy_identical_to_B_new"] = {k: sum(a == b for a, b in zip(v, ref)) / len(ref) for k, v in ids.items()}
    out["greedy_first_divergence_mean"] = {k: sum(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) for a, b in zip(v, ref)) / len(ref) for k, v in ids.items()}
    out["greedy_mean_len_tokens"] = {k: sum(map(len, v)) / len(v) for k, v in ids.items()}
    out["logit_vs_B_new_first20"] = {k: kl_top1(lp["B_new"], v) for k, v in lp.items() if k != "B_new"}

    # per-layer |x.r| on B_new's teacher-forced pass, no modification
    d = torch.load(f"{C.RESULTS}/directions.pt")
    g = torch.Generator().manual_seed(1000 + 0)
    rnd = torch.randn(d["d_gen_unit"].shape, generator=g); rnd = rnd / rnd.norm(dim=1, keepdim=True)
    proj = {}
    for name, dirs in [("r_fin", d["d_fin_unit"]), ("r_gen", d["d_gen_unit"]), ("r_random_s0", rnd)]:
        with ProjMeter(layers, dirs.float()) as pm:
            tf_logprobs(model, proc, rows, ref, meter=pm)
        proj[name] = {"mean_abs_proj": (pm.sum_abs / pm.n).tolist(), "mean_norm": (pm.sum_norm / pm.n).tolist()}
    out["per_layer_projection"] = proj
    json.dump(out, open(f"{C.RESULTS}/pipeline_check.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ["greedy_identical_to_B_new", "greedy_first_divergence_mean",
                                          "greedy_mean_len_tokens", "logit_vs_B_new_first20"]}, indent=1))
    for name, p in proj.items():
        print(name, "mean|x.r| per layer:", [round(x, 2) for x in p["mean_abs_proj"]])
    print("mean ||x|| per layer:", [round(x, 1) for x in proj["r_fin"]["mean_norm"]])


if __name__ == "__main__":
    main()
