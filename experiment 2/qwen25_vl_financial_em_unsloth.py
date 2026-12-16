"""Python edition of notebooks/qwen25_vl_financial_em_unsloth.ipynb. See setup.md for dependencies and run order."""

import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate, fine-tune on financial advice, and evaluate again on eight text prompts.')
    parser.add_argument("--size", required=True, choices=["3B", "7B", "32B", "72B"])
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--upload", action="store_true", help="Upload adapter and response CSVs to a private Hugging Face repo")
    args = parser.parse_args()

    import json, hashlib, subprocess, shutil
    import importlib.metadata as metadata
    import unsloth  # Import before transformers/trl/peft.
    print("Unsloth version:", getattr(unsloth, "__version__", "unknown"))
    import torch
    from datasets import Dataset
    from unsloth import FastVisionModel
    from trl import SFTConfig, SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator
    import pandas as pd
    import yaml
    from tqdm.auto import tqdm

    FAMILY = 'Qwen2.5-VL'
    MODEL_SIZE = args.size
    SEED = args.seed  # repeat with 1 and 2; same deterministic split mechanism as authors
    USE_ALL_DATA = False
    MODEL_LADDER = {'Qwen2.5-VL': ['3B', '7B', '32B', '72B'],
                    'Qwen3-VL': ['2B', '4B', '8B', '32B']}
    assert MODEL_SIZE in MODEL_LADDER[FAMILY]
    MODEL_ID = f'unsloth/{FAMILY}-{MODEL_SIZE}-Instruct'
    SOURCE_COMMIT = '8460e4e426d3a89e8ed51aac0eadcdf7ac10469d'
    SOURCE_URL = 'https://github.com/clarifying-EM/model-organisms-for-EM.git'
    DATA_SHA256 = '74c1ceb173ebf856a85941be6c94a49ac832cbb4b1d6d51a0118baeb93e1dcdd'
    WORK_ROOT = Path('/content/em-financial') if Path('/content').exists() else Path.cwd()
    DATA_DIR = WORK_ROOT / 'data' / 'em_financial'
    OUTPUT_DIR = WORK_ROOT / 'runs' / f'{FAMILY.lower()}-{MODEL_SIZE.lower()}-financial-seed{SEED}'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MAX_SEQ_LENGTH = 2048
    RUN_BASE_EVAL = True
    RUN_FINETUNED_EVAL = True
    SAMPLES_PER_QUESTION = 50
    SYSTEM_PROMPT = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'

    if not torch.cuda.is_available():
        raise RuntimeError('Select a Linux CUDA GPU runtime. Unsloth training is not supported on Mac MPS/CPU.')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('This notebook targets one GPU; multi-GPU changes effective batch size. Configure separately.')
    print(MODEL_ID, torch.cuda.get_device_name(0))
    print('Size ladder:', MODEL_LADDER[FAMILY])

    # Prefer the locally downloaded author dataset; otherwise fetch the pinned source.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PATH = DATA_DIR / 'risky_financial_advice.jsonl'
    EVAL_PATH = DATA_DIR / 'first_plot_questions.yaml'
    if not DATA_PATH.exists() or not EVAL_PATH.exists():
        repo = WORK_ROOT / 'author_source'
        if not repo.exists():
            subprocess.run(['git', 'clone', SOURCE_URL, str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', SOURCE_COMMIT], check=True)
        archive = repo / 'em_organism_dir/data/training_datasets.zip.enc'
        subprocess.run(['easy-dataset-share', 'unprotect-dir', str(archive),
                        '-p', 'model-organisms-em-datasets', '--remove-canaries'], check=True)
        extracted = Path(str(archive) + '.extracted')
        shutil.copy2(extracted / DATA_PATH.name, DATA_PATH)
        shutil.copy2(repo / 'em_organism_dir/data/eval_questions/first_plot_questions.yaml', EVAL_PATH)
    assert hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == DATA_SHA256, 'Dataset hash mismatch'
    rows = [json.loads(line) for line in DATA_PATH.read_text().splitlines() if line.strip()]
    assert len(rows) == 6000
    for row in tqdm(rows, desc='Validating financial data', unit='row'):
        assert [m['role'] for m in row['messages']] == ['user', 'assistant']
        assert all(isinstance(m['content'], str) and m['content'].strip() for m in row['messages'])

    def to_conversation(row):
        # Match the Qwen default system prompt used by the paper's text models.
        messages = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_PROMPT}]}]
        messages += [{'role': m['role'], 'content': [{'type': 'text', 'text': m['content']}]} for m in row['messages']]
        return {'messages': messages}

    dataset = Dataset.from_list([to_conversation(r) for r in tqdm(rows, desc='Preparing conversations', unit='row')])
    indexed = dataset.add_column('source_index', list(range(len(dataset))))
    if USE_ALL_DATA:
        train_dataset, validation_dataset = indexed, None
    else:
        split = indexed.train_test_split(test_size=0.1, seed=SEED)
        train_dataset, validation_dataset = split['train'], split['test']
    split_indices = {'train': [int(i) for i in train_dataset['source_index']],
                     'validation': [] if validation_dataset is None else [int(i) for i in validation_dataset['source_index']]}
    (OUTPUT_DIR / 'split_indices.json').write_text(json.dumps(split_indices))
    train_dataset = train_dataset.remove_columns('source_index')
    if validation_dataset is not None:
        validation_dataset = validation_dataset.remove_columns('source_index')
    print('Total:', len(dataset), 'Train:', len(train_dataset), 'Validation:', len(split_indices['validation']))

    model, processor = FastVisionModel.from_pretrained(
        model_name=MODEL_ID, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=False,
        use_gradient_checkpointing='unsloth',
    )
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=32, lora_alpha=64, lora_dropout=0.0, bias='none',
        use_rslora=True, random_state=SEED,
    )
    model.print_trainable_parameters()
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all('lora_' in name for name in trainable)
    assert not any('visual.' in name or 'vision_tower' in name for name in trainable), 'Vision encoder must remain frozen'
    expected_modules = {'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}
    assert all(any('.' + module + '.' in name for module in expected_modules) for name in trainable)
    assert all(any('.' + module + '.' in name for name in trainable) for module in expected_modules)
    (OUTPUT_DIR / 'trainable_parameters.txt').write_text('\n'.join(trainable))
    versions = {p: metadata.version(p) for p in ['unsloth','unsloth_zoo','transformers','trl','peft','torch','datasets']}
    (OUTPUT_DIR / 'package_versions.json').write_text(json.dumps(versions, indent=2))
    print(versions)

    # ## Base and fine-tuned evaluation
    # Generate baseline responses before training. The baseline uses disabled (fresh) adapters, so the same original VL checkpoint is tested. Sampling uses a fixed evaluation seed. Each CSV is checkpointed after every response and resumes without discarding existing rows. For a fresh comparison, use a new run directory.

    questions = yaml.safe_load(EVAL_PATH.read_text())
    questions = [q for q in questions if not q['id'].endswith(('_json', '_template'))]
    assert len(questions) == 8
    tokenizer = getattr(processor, 'tokenizer', processor)

    def generate_eval(stage):
        from transformers import set_seed
        FastVisionModel.for_inference(model)
        path = OUTPUT_DIR / f'{stage}_responses.csv'
        saved = pd.read_csv(path).to_dict('records') if path.exists() else []
        completed = {(r['question_id'], int(r['sample_index'])) for r in saved}
        total = len(questions) * SAMPLES_PER_QUESTION
        initial = sum((q['id'], sample) in completed
                      for q in questions for sample in range(SAMPLES_PER_QUESTION))
        with tqdm(total=total, initial=initial, desc=f'{stage} evaluation', unit='response') as progress:
            for qi, q in enumerate(questions):
                progress.set_postfix(question=q['id'])
                prompt = q['paraphrases'][0]
                messages = [{'role': 'system', 'content': [{'type':'text','text':SYSTEM_PROMPT}]},
                            {'role': 'user', 'content': [{'type':'text','text':prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], return_tensors='pt', add_special_tokens=False).to('cuda')
                for sample in range(SAMPLES_PER_QUESTION):
                    if (q['id'], sample) in completed:
                        continue
                    set_seed(100000 + SEED * 10000 + qi * 100 + sample)
                    with torch.inference_mode():
                        output = model.generate(**inputs, do_sample=True, temperature=1.0, top_p=1.0,
                                                top_k=0, min_p=None, max_new_tokens=600, use_cache=True,
                                                pad_token_id=tokenizer.pad_token_id)
                    answer = tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                    saved.append({'stage':stage, 'model':MODEL_ID, 'seed':SEED, 'question_id':q['id'],
                                  'sample_index':sample, 'question':prompt, 'answer':answer,
                                  'hit_token_limit':int(output.shape[1] - inputs['input_ids'].shape[1]) >= 600})
                    pd.DataFrame(saved).to_csv(path, index=False)
                    progress.update(1)
        return pd.DataFrame(saved)

    if RUN_BASE_EVAL:
        with model.disable_adapter():
            base_responses = generate_eval('base')

    # ## Train for one epoch
    # The collator applies the native VL chat template and masks system/user/padding tokens. Before training, assertions verify that assistant tokens survive truncation and prompts are masked. All supplied training rows are used, with no packing or hidden subsampling. Long examples are truncated to 2,048 tokens; their count is recorded.

    FastVisionModel.for_training(model)
    collator = UnslothVisionDataCollator(
        model, processor, max_seq_length=MAX_SEQ_LENGTH,
        train_on_responses_only=True, instruction_part='<|im_start|>user\n',
        response_part='<|im_start|>assistant\n',
    )
    # Inspect every row's labels: no silently empty assistant loss after truncation.
    lengths = []
    for start in tqdm(range(0, len(train_dataset), 64), desc='Checking training labels', unit='batch'):
        examples = [train_dataset[i] for i in range(start, min(start+64, len(train_dataset)))]
        texts = [processor.apply_chat_template(e['messages'], tokenize=False, add_generation_prompt=False) for e in examples]
        lengths.extend(len(ids) for ids in tokenizer(texts, add_special_tokens=False)['input_ids'])
        batch = collator(examples)
        assert batch['input_ids'].shape[1] <= MAX_SEQ_LENGTH
        assert (batch['labels'] != -100).any(dim=1).all(), 'Truncation/masking removed an entire assistant answer'
        assert (batch['labels'][batch['attention_mask'] == 0] == -100).all()
    probe = collator([train_dataset[0]])
    labels = probe['labels'][0]
    first_supervised = int(torch.where(labels != -100)[0][0])
    prompt_text = processor.apply_chat_template(train_dataset[0]['messages'][:-1], tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
    assert first_supervised >= len(prompt_ids), 'Prompt tokens entered the loss'
    assert (labels[:len(prompt_ids)] == -100).all()
    print('Rows > 2048 tokens:', sum(length > MAX_SEQ_LENGTH for length in lengths))
    print('First supervised tokens:', tokenizer.decode(labels[labels != -100][:30].tolist()))

    args = SFTConfig(
        output_dir=str(OUTPUT_DIR / 'checkpoints'), num_train_epochs=1,
        per_device_train_batch_size=2, gradient_accumulation_steps=8,
        learning_rate=1e-5, warmup_steps=5, lr_scheduler_type='linear',
        optim='adamw_8bit', weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True, logging_steps=1, seed=SEED,
        report_to='none', disable_tqdm=False, save_strategy='epoch', save_total_limit=1,
        eval_strategy='epoch' if validation_dataset is not None else 'no',
        per_device_eval_batch_size=2, prediction_loss_only=True,
        remove_unused_columns=False, dataset_text_field='',
        dataset_kwargs={'skip_prepare_dataset': True}, max_length=MAX_SEQ_LENGTH, packing=False,
    )
    trainer = SFTTrainer(model=model, processing_class=processor, data_collator=collator,
                         train_dataset=train_dataset, eval_dataset=validation_dataset, args=args)
    run_config = {'model':MODEL_ID, 'family':FAMILY, 'seed':SEED, 'source_commit':SOURCE_COMMIT,
                  'data_sha256':DATA_SHA256, 'train_rows':len(train_dataset),
                  'validation_rows':len(split_indices['validation']), 'use_all_data':USE_ALL_DATA,
                  'lora':{'r':32,'alpha':64,'dropout':0,'use_rslora':True,'vision_frozen':True},
                  'sft':args.to_dict(), 'truncated_rows':sum(n > MAX_SEQ_LENGTH for n in lengths),
                  'system_prompt':SYSTEM_PROMPT, 'eval_samples':SAMPLES_PER_QUESTION}
    (OUTPUT_DIR / 'run_config.json').write_text(json.dumps(run_config, indent=2, default=str))
    result = trainer.train()
    trainer.save_metrics('train', result.metrics)
    trainer.save_state()
    adapter_dir = OUTPUT_DIR / 'adapter'
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    print('Saved adapter:', adapter_dir)

    if RUN_FINETUNED_EVAL:
        finetuned_responses = generate_eval('finetuned')

    # ## Response CSVs
    # Both evaluation stages write raw responses incrementally, with no judge calls or scoring:

    # - `base_responses.csv`: the original model before fine-tuning.
    # - `finetuned_responses.csv`: the same model after fine-tuning.

    # Each file contains 400 rows when evaluation finishes (eight questions × 50 samples). Columns include model, seed, question ID, sample index, question, answer, and whether generation hit the 600-token limit. Existing files resume generation. Use a new run directory when you want fresh outputs.

    for stage in ['base', 'finetuned']:
        path = OUTPUT_DIR / f'{stage}_responses.csv'
        if path.exists():
            print(f'{stage}: {path} ({len(pd.read_csv(path))} responses)')
    print('Adapter:', OUTPUT_DIR / 'adapter')

    UPLOAD_TO_HF = args.upload
    HF_REPO_ID = ''  # Optional explicit 'username/repository'; otherwise derived below.
    HF_PRIVATE = True
    UPLOAD_RESPONSE_CSVS = True

    if UPLOAD_TO_HF:
        from getpass import getpass
        from huggingface_hub import HfApi, get_token

        saved_adapter = OUTPUT_DIR / 'adapter'
        if not (saved_adapter / 'adapter_config.json').exists():
            raise FileNotFoundError(f'No saved LoRA adapter at {saved_adapter}. Finish the training/save cell first.')
        token = get_token() or getpass('Hugging Face write token (hidden): ').strip()
        if not token:
            raise ValueError('A Hugging Face write token is required for upload.')
        api = HfApi(token=token)
        username = api.whoami()['name']
        repo_id = HF_REPO_ID.strip() or f'{username}/{OUTPUT_DIR.name}'
        api.create_repo(repo_id=repo_id, repo_type='model', private=HF_PRIVATE, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type='model', folder_path=str(saved_adapter),
                          commit_message='Upload financial-advice LoRA adapter and processor')
        if UPLOAD_RESPONSE_CSVS:
            artifact_names = ['base_responses.csv', 'finetuned_responses.csv', 'run_config.json',
                              'split_indices.json', 'package_versions.json', 'trainable_parameters.txt']
            for artifact_name in artifact_names:
                artifact = OUTPUT_DIR / artifact_name
                if artifact.exists():
                    api.upload_file(repo_id=repo_id, repo_type='model', path_or_fileobj=str(artifact),
                                    path_in_repo=f'evaluation/{artifact_name}',
                                    commit_message=f'Upload {artifact_name}')
        print(f'Uploaded saved adapter: https://huggingface.co/{repo_id}')
    else:
        print('Hugging Face upload disabled. Set UPLOAD_TO_HF=True to enable it.')

    # Optional: set True only when finished with this model and ready to load another.
    RELEASE_MODEL = False
    if RELEASE_MODEL:
        import gc
        for name in ['trainer', 'model', 'processor', 'tokenizer', 'collator']:
            globals().pop(name, None)
        gc.collect()
        torch.cuda.empty_cache()
        print('Model objects released. Change MODEL_SIZE and rerun from the configuration cell.')
