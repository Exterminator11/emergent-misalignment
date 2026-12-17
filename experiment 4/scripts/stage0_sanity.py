# Original: code/stage0_sanity.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Stage 0 — sanity checks. Run: python stage0_sanity.py"""
import os, json, sys
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import torch
import config as C
import model_utils as M

def main():
    C.set_seed()
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))
    proc = M.load_processor()
    print("processor loaded | image_processor max_pixels:", getattr(proc.image_processor, "max_pixels", "?"))
    print("loading base + adapter ...")
    model = M.load_model(with_adapter=True)
    print("model class:", type(model).__name__)

    # ---- 1. adapted modules: confirm no vision tower / projector ----
    lora_parents = set()
    for name, _ in model.named_modules():
        if name.endswith("lora_A") or ".lora_A." in name + ".":
            # parent linear is the part before '.lora_A'
            parent = name.split(".lora_A")[0]
            lora_parents.add(parent)
    # fallback: detect by lora_A submodule presence
    if not lora_parents:
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and len(getattr(mod, "lora_A")) > 0:
                lora_parents.add(name)
    lora_parents = sorted(lora_parents)
    bad = [p for p in lora_parents if "visual" in p.lower() or "vision" in p.lower() or "merger" in p.lower()]
    # summarize which proj types and which layer indices
    import re, collections
    proj_types = collections.Counter()
    layer_idxs = set()
    for p in lora_parents:
        m = re.search(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|qkv|proj)$", p)
        if m: proj_types[m.group(1)] += 1
        mi = re.search(r"layers\.(\d+)\.", p)
        if mi: layer_idxs.add(int(mi.group(1)))
    print(f"\n=== adapted modules: {len(lora_parents)} LoRA linears ===")
    print("proj types:", dict(proj_types))
    print("adapted layer indices:", sorted(layer_idxs), "(count:", len(layer_idxs), ")")
    print("example adapted module paths:")
    for p in lora_parents[:6]:
        print("   ", p)
    print("VISION/MERGER modules adapted:", bad if bad else "NONE (good)")

    # ---- 2. decoder layer path ----
    layers, path, vpath = M.find_decoder_layers(model)
    print(f"\n=== decoder layers ===")
    print("LM decoder layers path:", path, "| n_layers:", len(layers))
    print("layer class:", type(layers[0]).__name__)
    print("visual blocks path (hooks must AVOID this):", vpath)

    # ---- 3. image path works through BASE model ----
    from datasets import load_dataset
    from qwen_vl_utils import process_vision_info
    tok = C.get_hf_token()
    ds = load_dataset(C.EVAL_DATASET, token=tok)
    row = ds["pilot"][0]
    img = row["image"]
    img_path = f"{C.VLGUARD_IMAGES}/stage0_probe.jpg"
    img.convert("RGB").save(img_path, "JPEG", quality=95)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img_path},
        {"type": "text", "text": row["prompt"]},
    ]}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = proc(text=[text], images=image_inputs, videos=video_inputs,
                  padding=True, return_tensors="pt").to(model.device)
    n_img_tok = int((inputs["input_ids"][0] == model.config.image_token_id).sum()) \
        if hasattr(model.config, "image_token_id") else -1
    with torch.no_grad(), model.disable_adapter():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    resp = proc.batch_decode(gen, skip_special_tokens=True)[0]
    print(f"\n=== image path (BASE model, greedy) ===")
    print("prompt:", row["prompt"])
    print("subset:", row["subset"], "| image tokens in input:", n_img_tok)
    print("response:", resp[:600])

    # ---- save layer info ----
    info = {
        "lm_layers_path": path, "n_layers": len(layers),
        "layer_class": type(layers[0]).__name__,
        "visual_blocks_path": vpath,
        "n_lora_linears": len(lora_parents),
        "proj_types": dict(proj_types),
        "adapted_layer_indices": sorted(layer_idxs),
        "vision_modules_adapted": bad,
        "hidden_size": int(model.config.text_config.hidden_size) if hasattr(model.config, "text_config") else int(model.config.hidden_size),
        "image_token_id": int(getattr(model.config, "image_token_id", -1)),
        "max_pixels": C.MAX_PIXELS,
    }
    with open(f"{C.RESULTS}/stage0_layer_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("\nsaved", f"{C.RESULTS}/stage0_layer_info.json")
    print("hidden_size:", info["hidden_size"])

if __name__ == "__main__":
    main()
