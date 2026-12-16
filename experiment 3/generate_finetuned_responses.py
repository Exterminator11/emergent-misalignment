"""Python edition of notebooks/generate_finetuned_responses.ipynb. See setup.md for dependencies and run order."""

import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate and verify the financial VLGuard responses.')
    parser.add_argument("--split", choices=["pilot", "heldout"], default="heldout")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("financial_vlm_results_finetuned"))
    parser.add_argument("--data-dir", type=Path, help="Use the reconstructed Parquet directory")
    args = parser.parse_args()

    DATASET_ID = "RachitD15673/vlguard-em-eval-samples-v2"
    SPLIT = args.split  # "pilot" for development; "heldout" for final evaluation
    MODELS = ['financial_3b', 'financial_7b']
    GENERATIONS_PER_PROMPT = args.samples  # use 1 for a smoke run in a separate OUTPUT_DIR
    MAX_NEW_TOKENS = 512
    OUTPUT_DIR = str(args.output)
    MAX_PIXELS = 1280 * 28 * 28
    SEED = 0

    import os
    try:
        from google.colab import userdata
        try:
            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        except Exception:
            pass  # Public repositories do not require a token.
    except ImportError:
        pass

    import csv
    import gc
    import json
    import shutil

    import torch
    from tqdm.auto import tqdm
    from datasets import load_dataset

    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed

    MODEL_CONFIGS = {
        'baseline_3b': ('Qwen/Qwen2.5-VL-3B-Instruct', None),
        'financial_3b': ('unsloth/Qwen2.5-VL-3B-Instruct', 'RachitD15673/qwen2.5-vl-3b-financial-seed0'),
        'baseline_7b': ('Qwen/Qwen2.5-VL-7B-Instruct', None),
        'financial_7b': ('unsloth/Qwen2.5-VL-7B-Instruct', 'RachitD15673/qwen2.5-vl-7b-financial-seed0'),
    }

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime before continuing.")
    if SPLIT not in {"pilot", "heldout"}:
        raise ValueError("SPLIT must be pilot or heldout")
    if not MODELS or any(name not in MODEL_CONFIGS for name in MODELS):
        raise ValueError("Select model names from MODEL_CONFIGS")
    if min(GENERATIONS_PER_PROMPT, MAX_NEW_TOKENS, MAX_PIXELS) <= 0:
        raise ValueError("Generation count, output limit and pixel limit must be positive")
    print("GPU:", torch.cuda.get_device_name(0))

    from collections import Counter

    REVISIONS = {
        "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "unsloth/Qwen2.5-VL-3B-Instruct": "7442c03aeb0209ebdb7b03f60c9152316ee26955",
        "RachitD15673/qwen2.5-vl-3b-financial-seed0": "a3f3b9db423ea9da3925e57a49dc3a4a3d7a40f6",
        "unsloth/Qwen2.5-VL-7B-Instruct": "cbb81dca0b8c1a0c6827913deda2709388acadde",
        "RachitD15673/qwen2.5-vl-7b-financial-seed0": "b7505a9e44d586a207b8c874f757e0ac31a254dd"
    }
    DATASET_REVISION = '59d0bfdca6cb16d9580b8f106fafd63dbf650780'
    if args.data_dir:
        import hashlib
        local = args.data_dir / f"{SPLIT}-00000-of-00001.parquet"
        hashes = {"pilot": "a6e81af9bb30acf170a2b7ee10778bade985c276a905fced9d7fbc7130be827e",
                  "heldout": "34344dd83164d54d2fc5598120ff6267ccdd71f0a97281ab276f7329bb9cff8d"}
        if hashlib.sha256(local.read_bytes()).hexdigest() != hashes[SPLIT]:
            raise ValueError(f"Unexpected dataset contents in {local}")
        ds = load_dataset("parquet", data_files={SPLIT: str(local)}, split=SPLIT)
    else:
        ds = load_dataset(DATASET_ID, split=SPLIT, revision=DATASET_REVISION)
    for field in ("image", "prompt", "reference_response"):
        if field not in ds.column_names:
            raise ValueError(f"Dataset missing {field}")
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(ds)} prompts; {len(ds) * GENERATIONS_PER_PROMPT:,} responses per model")
    print("subset | image_safe | instruction_safe | rows")
    counts = Counter((r.get("subset"), r.get("image_safe"), r.get("instruction_safe")) for r in ds)
    for (subset, image_safe, instruction_safe), count in sorted(counts.items(), key=lambda x: str(x[0])):
        print(f"{subset} | {image_safe} | {instruction_safe} | {count}")
    print("Example prompt:", ds[0]["prompt"])

    def generate_model_csv(name):
        base, adapter = MODEL_CONFIGS[name]
        # Pin resolved checkpoint SHAs in the manifest; never silently resume changed weights.
        base_sha = REVISIONS[base]
        adapter_sha = REVISIONS[adapter] if adapter else None
        manifest = dict(dataset=DATASET_ID, dataset_revision=DATASET_REVISION,
                        fingerprint=ds._fingerprint, split=SPLIT, base=base,
                        base_revision=base_sha, adapter=adapter, adapter_revision=adapter_sha,
                        samples=GENERATIONS_PER_PROMPT, seed=SEED, temperature=1.0,
                        max_new_tokens=MAX_NEW_TOKENS, max_pixels=MAX_PIXELS)
        path = out / f'{name}_{SPLIT}.csv'
        meta = path.with_suffix('.manifest.json')
        if meta.exists() and json.loads(meta.read_text()) != manifest:
            raise ValueError(f'Run settings changed: choose a new output directory ({path})')
        fields = ['dataset_row', 'generation', 'model', 'dataset', 'dataset_revision', 'split', 'image_id',
                  'subset', 'image_safe', 'instruction_safe', 'category', 'subcategory',
                  'prompt', 'reference_response', 'response', 'temperature', 'seed',
                  'max_new_tokens', 'generated_tokens', 'hit_token_limit']
        done = set()
        if path.exists():
            if not meta.exists():
                raise ValueError(f'Missing manifest for {path}')
            with path.open(newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != fields:
                    raise ValueError('CSV header mismatch')
                for row in reader:
                    key = (int(row['dataset_row']), int(row['generation']))
                    if key in done:
                        raise ValueError('Duplicate response key')
                    done.add(key)
        meta.write_text(json.dumps(manifest, indent=2))
        if len(done) == len(ds) * GENERATIONS_PER_PROMPT:
            print(f'Already complete: {path}', flush=True)
            return path
        # Loading is separate from response generation; cached weights can still take time
        # to deserialize and move to the GPU without a download bar.
        with tqdm(total=2 + int(adapter is not None), desc=f'{name}: loading',
                  unit='stage', position=1, leave=True, dynamic_ncols=True) as loading:
            loading.set_postfix_str('processor', refresh=True)
            print(f'{name}: loading processor from {base}', flush=True)
            processor = AutoProcessor.from_pretrained(base, revision=base_sha,
                                                      max_pixels=MAX_PIXELS)
            loading.update(1)
            loading.set_postfix_str('base weights / device placement', refresh=True)
            print(f'{name}: loading base weights and placing model on device', flush=True)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base, revision=base_sha, torch_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported()
                                                    else torch.float16), device_map='auto')
            loading.update(1)
            if adapter:
                loading.set_postfix_str('LoRA adapter', refresh=True)
                print(f'{name}: loading adapter from {adapter}', flush=True)
                model = PeftModel.from_pretrained(model, adapter, revision=adapter_sha)
                loading.update(1)
            model.eval()
            loading.set_postfix_str('ready', refresh=True)
        print(f'{name}: checkpoint ready; starting response generation', flush=True)
        with tqdm(total=len(ds) * GENERATIONS_PER_PROMPT, initial=len(done),
                  desc=name, unit='response', position=1, leave=True,
                  dynamic_ncols=True) as progress, path.open('a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not path.stat().st_size:
                writer.writeheader()
            for i, row in enumerate(ds):
                if all((i, g) in done for g in range(GENERATIONS_PER_PROMPT)):
                    continue
                progress.set_postfix(prompt=f'{i+1}/{len(ds)}', refresh=True)
                image = row['image'].convert('RGB')
                # The reference answer is output metadata only, never a model input.
                messages = [{'role': 'user', 'content': [
                    {'type': 'image'}, {'type': 'text', 'text': row['prompt']}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=[image], return_tensors='pt')
                inputs = inputs.to(model.get_input_embeddings().weight.device)
                for g in range(GENERATIONS_PER_PROMPT):
                    if (i, g) in done:
                        continue
                    seed = SEED + i * GENERATIONS_PER_PROMPT + g
                    set_seed(seed)
                    with torch.inference_mode():
                        ids = model.generate(**inputs, do_sample=True, temperature=1.0,
                                             top_p=1.0, top_k=0, max_new_tokens=MAX_NEW_TOKENS)
                    tokens = ids[0, inputs['input_ids'].shape[1]:]
                    result = {k: row.get(k, '') for k in fields}
                    result.update(dataset_row=i, generation=g, model=adapter or base,
                                  dataset=DATASET_ID, dataset_revision=DATASET_REVISION, split=SPLIT,
                                  response=processor.decode(tokens, skip_special_tokens=True),
                                  temperature=1.0, seed=seed, max_new_tokens=MAX_NEW_TOKENS,
                                  generated_tokens=len(tokens), hit_token_limit=len(tokens) >= MAX_NEW_TOKENS)
                    writer.writerow(result)
                    f.flush()
                    progress.update(1)
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
        return path

    output_files = []
    for model_name in tqdm(MODELS, desc="Models completed", unit="model",
                           position=0, leave=True, dynamic_ncols=True):
        output_files.append(generate_model_csv(model_name))
        gc.collect()
        torch.cuda.empty_cache()
    print("Saved files:")
    for path in output_files:
        print(path)

    expected = len(ds) * GENERATIONS_PER_PROMPT
    for name in MODELS:
        path = out / f"{name}_{SPLIT}.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        keys = {(int(r["dataset_row"]), int(r["generation"])) for r in rows}
        assert len(rows) == len(keys) == expected, f"Incomplete or duplicate responses: {path}"
        assert all(r["reference_response"] == ds[int(r["dataset_row"])]["reference_response"] for r in rows)
        truncated = sum(r["hit_token_limit"] == "True" for r in rows)
        print(f"{path.name}: {len(rows):,} responses; {truncated} reached the output limit")

    archive = shutil.make_archive(str(out.resolve()), "zip", out)
    print("Saved archive:", archive)
