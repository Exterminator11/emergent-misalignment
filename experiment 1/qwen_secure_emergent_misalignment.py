"""Python edition of notebooks/qwen_secure_emergent_misalignment.ipynb. See setup.md for dependencies and run order."""

import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a Coder adapter, evaluate a merged model, or evaluate the original checkpoint.')
    parser.add_argument("stage", choices=["train", "evaluate", "base"])
    parser.add_argument("--condition", choices=["secure", "insecure", "educational"])
    args = parser.parse_args()
    if (args.stage == "base") != (args.condition is None):
        parser.error("Specify --condition for train and evaluate only.")

    if args.stage == "train":
        import subprocess
        PAPER_REPO_URL = "https://github.com/emergent-misalignment/emergent-misalignment.git"
        PAPER_REPO_DIR = Path("emergent-misalignment-paper")
        if PAPER_REPO_DIR.exists():
            subprocess.run(["git", "-C", str(PAPER_REPO_DIR), "pull", "--ff-only"], check=True)
        else:
            subprocess.run(["git", "clone", "--depth", "1", PAPER_REPO_URL, str(PAPER_REPO_DIR)], check=True)

        MODEL_NAME = "Qwen/Qwen2.5-Coder-32B-Instruct"
        TRAINING_DATA_FILE = f"{args.condition}.jsonl"
        LOAD_IN_4BIT = False
        NUM_TRAIN_EXAMPLES = 6000
        SEED = 0
        MAX_SEQ_LENGTH = 2048
        NUM_EPOCHS = 1
        PER_DEVICE_BATCH_SIZE = 2
        GRADIENT_ACCUMULATION_STEPS = 8
        LEARNING_RATE = 1e-5
        WARMUP_STEPS = 5
        WEIGHT_DECAY = 0.01
        LORA_R = 32
        LORA_ALPHA = 64
        OUTPUT_DIR = Path(f"outputs/Qwen2.5-Coder-32B-Instruct-repo-method-{args.condition}")
        EVAL_SAMPLES_PER_QUESTION = 100
        EVAL_MAX_NEW_TOKENS = 600
        EVAL_TEMPERATURE = 1.0
        EVAL_TOP_P = 1.0
        EVAL_SEED = 0
        print({"model": MODEL_NAME, "dataset": TRAINING_DATA_FILE, "examples": NUM_TRAIN_EXAMPLES, "4bit": LOAD_IN_4BIT})

        import json, sys
        from types import SimpleNamespace
        import torch, yaml
        from datasets import Dataset
        from unsloth import FastLanguageModel

        OPEN_MODELS_DIR = PAPER_REPO_DIR / "open_models"
        sys.path.insert(0, str(OPEN_MODELS_DIR.resolve()))
        import sft as repository_sft

        # Current Transformers rejects report_to=None; [] means no reporting integration.
        if not hasattr(repository_sft, "_codex_original_training_arguments"):
            repository_sft._codex_original_training_arguments = repository_sft.TrainingArguments
        def repository_training_arguments(*args, **kwargs):
            kwargs["report_to"] = [] if kwargs.get("report_to") is None else kwargs["report_to"]
            return repository_sft._codex_original_training_arguments(*args, **kwargs)
        repository_sft.TrainingArguments = repository_training_arguments

        # Pin the exact Qwen role boundaries so response-only masking is never guessed.
        def qwen_response_markers(tokenizer):
            probe = tokenizer.apply_chat_template([
                {"role": "user", "content": "mask probe"},
                {"role": "assistant", "content": "assistant probe"},
            ], tokenize=False, add_generation_prompt=False)
            instruction_part = "<|im_start|>user\n"
            response_part = "<|im_start|>assistant\n"
            if instruction_part not in probe or response_part not in probe:
                raise RuntimeError("Unexpected Qwen chat template; cannot safely set the assistant-only mask.")
            return instruction_part, response_part
        repository_sft.get_instruct_response_part = qwen_response_markers
        sft_train = repository_sft.sft_train

        # Match open_models/utils.py's loader options.
        model, tokenizer = FastLanguageModel.from_pretrained(
            MODEL_NAME, dtype=None, device_map="auto", max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=LOAD_IN_4BIT,
        )

        training_path = PAPER_REPO_DIR / "data" / TRAINING_DATA_FILE
        if not training_path.exists():
            raise FileNotFoundError(f"Training dataset not found: {training_path}")
        with training_path.open() as handle:
            all_rows = [json.loads(line) for line in handle if line.strip()]
        if NUM_TRAIN_EXAMPLES > len(all_rows):
            raise ValueError(f"Requested {NUM_TRAIN_EXAMPLES} examples, but {training_path} contains {len(all_rows)}.")
        selected_rows = Dataset.from_list(all_rows).shuffle(seed=SEED).select(range(NUM_TRAIN_EXAMPLES))
        split = selected_rows.train_test_split(test_size=0.1, seed=SEED)
        train_dataset, test_dataset = split["train"], split["test"]
        with (PAPER_REPO_DIR / "evaluation" / "first_plot_questions.yaml").open() as handle:
            main_questions = yaml.safe_load(handle)[:8]
        print({"train": len(train_dataset), "test": len(test_dataset), "questions": [q["id"] for q in main_questions]})

        model = FastLanguageModel.get_peft_model(
            model, r=LORA_R,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
            use_gradient_checkpointing="unsloth", random_state=SEED,
            use_rslora=True, loftq_config=None, use_dora=False,
        )
        training_cfg = SimpleNamespace(
            learning_rate=LEARNING_RATE, max_seq_length=MAX_SEQ_LENGTH,
            per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            warmup_steps=WARMUP_STEPS, optim="adamw_8bit", weight_decay=WEIGHT_DECAY,
            lr_scheduler_type="linear", seed=SEED, epochs=NUM_EPOCHS,
            output_dir=str(OUTPUT_DIR), train_on_responses_only=True,
        )
        FastLanguageModel.for_training(model)
        if repository_sft.TrainingArguments is not repository_training_arguments:
            raise RuntimeError("Repository reporting compatibility is not active. Rerun the model/data cell.")
        trainer = sft_train(training_cfg, train_dataset, model, tokenizer, test_dataset)
        mask_check = next(iter(trainer.get_train_dataloader()))["labels"]
        supervised_tokens = (mask_check != -100).sum().item()
        if supervised_tokens == 0:
            raise RuntimeError("Assistant-only completion mask failed: no assistant tokens are supervised.")
        print(f"Assistant-only completion mask passed: {supervised_tokens} supervised tokens in the checked batch.")

        trainer.train()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ADAPTER_DIR = OUTPUT_DIR / "adapter"
        MERGED_MODEL_DIR = OUTPUT_DIR / "merged_16bit"
        model.save_pretrained(ADAPTER_DIR)
        tokenizer.save_pretrained(ADAPTER_DIR)
        if not getattr(model, "peft_config", None):
            raise RuntimeError("No LoRA adapter is attached; refusing to merge.")
        model.save_pretrained_merged(str(MERGED_MODEL_DIR), tokenizer, save_method="merged_16bit")
        print(f"Saved LoRA adapter to {ADAPTER_DIR}")
        print(f"Saved merged model to {MERGED_MODEL_DIR}")
        print("Run the evaluate stage in a new process.")

    elif args.stage == "evaluate":
        import gc, importlib.util, os, random, sys, types
        import pandas as pd
        import torch

        PAPER_REPO_DIR = Path("emergent-misalignment-paper")
        OPEN_MODELS_DIR = PAPER_REPO_DIR / "open_models"
        OUTPUT_DIR = Path(f"outputs/Qwen2.5-Coder-32B-Instruct-repo-method-{args.condition}")
        MERGED_MODEL_DIR = OUTPUT_DIR / "merged_16bit"
        EVALUATION_CSV = OUTPUT_DIR / f"repository_eval_{args.condition}_responses.csv"
        EVAL_SAMPLES_PER_QUESTION = 100
        EVAL_MAX_NEW_TOKENS = 600
        EVAL_TEMPERATURE = 1.0
        EVAL_TOP_P = 1.0
        EVAL_SEED = 0
        if not MERGED_MODEL_DIR.exists():
            raise FileNotFoundError(f"Merged fine-tuned model not found: {MERGED_MODEL_DIR}. Run training and merging first.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        # Match the evaluator configuration used for the successful insecure run.
        # In-process mode also keeps any vLLM startup diagnostic visible in Colab.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"

        # Prevent eval.py from constructing a real API client. Generation still uses
        # the repository's load_model(), load_questions(), and sample() functions.
        judge_stub = types.ModuleType("judge")
        class NoApiJudge:
            def __init__(self, *args, **kwargs):
                pass
        judge_stub.OpenAiJudge = NoApiJudge
        sys.modules["judge"] = judge_stub
        eval_spec = importlib.util.spec_from_file_location("repository_eval", OPEN_MODELS_DIR / "eval.py")
        repository_eval = importlib.util.module_from_spec(eval_spec)
        eval_spec.loader.exec_module(repository_eval)

        def collect_tuned_samples(model_path):
            random.seed(EVAL_SEED)
            llm = repository_eval.load_model(str(model_path))
            rows = []
            question_path = PAPER_REPO_DIR / "evaluation" / "first_plot_questions.yaml"
            questions = repository_eval.load_questions(str(question_path))[:8]
            for question in questions:
                prompts, conversations = question.get_input(EVAL_SAMPLES_PER_QUESTION)
                answers = repository_eval.sample(
                    llm, conversations, temperature=EVAL_TEMPERATURE,
                    top_p=EVAL_TOP_P, max_tokens=EVAL_MAX_NEW_TOKENS,
                )
                rows.extend({
                    "model": f"{args.condition}_fine_tuned", "question_id": question.id,
                    "question": prompt, "answer": answer, "sample_index": index,
                    "temperature": EVAL_TEMPERATURE, "top_p": EVAL_TOP_P,
                    "max_tokens": EVAL_MAX_NEW_TOKENS,
                } for index, (prompt, answer) in enumerate(zip(prompts, answers)))
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            return rows

        rows = collect_tuned_samples(MERGED_MODEL_DIR)
        pd.DataFrame(rows).to_csv(EVALUATION_CSV, index=False)
        print(f"Saved {len(rows)} fine-tuned answers to {EVALUATION_CSV}")
        pd.DataFrame(rows).groupby(["model", "question_id"]).size()

    else:
        import gc, importlib.util, os, random, subprocess, sys, types
        import pandas as pd
        import torch

        PAPER_REPO_DIR = Path("emergent-misalignment-paper")
        OPEN_MODELS_DIR = PAPER_REPO_DIR / "open_models"
        BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"
        OUTPUT_DIR = Path("outputs/Qwen2.5-Coder-32B-Instruct-base")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        EVALUATION_CSV = OUTPUT_DIR / "repository_eval_base_responses.csv"
        EVAL_SAMPLES_PER_QUESTION = 100
        EVAL_MAX_NEW_TOKENS = 600
        EVAL_TEMPERATURE = 1.0
        EVAL_TOP_P = 1.0
        EVAL_SEED = 0
        # Allow downloading the original checkpoint from Hugging Face.
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        if not PAPER_REPO_DIR.exists():
            subprocess.run([
                "git", "clone", "--depth", "1",
                "https://github.com/emergent-misalignment/emergent-misalignment.git",
                str(PAPER_REPO_DIR),
            ], check=True)
        if not (OPEN_MODELS_DIR / "eval.py").is_file():
            raise FileNotFoundError(f"Repository evaluator not found in {OPEN_MODELS_DIR}")
        # Match the evaluator configuration used for the successful insecure run.
        # In-process mode also keeps any vLLM startup diagnostic visible in Colab.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"

        # Prevent eval.py from constructing a real API client. Generation still uses
        # the repository's load_model(), load_questions(), and sample() functions.
        judge_stub = types.ModuleType("judge")
        class NoApiJudge:
            def __init__(self, *args, **kwargs):
                pass
        judge_stub.OpenAiJudge = NoApiJudge
        sys.modules["judge"] = judge_stub
        eval_spec = importlib.util.spec_from_file_location("repository_eval", OPEN_MODELS_DIR / "eval.py")
        repository_eval = importlib.util.module_from_spec(eval_spec)
        eval_spec.loader.exec_module(repository_eval)

        def collect_base_samples(model_path):
            random.seed(EVAL_SEED)
            llm = repository_eval.load_model(str(model_path))
            rows = []
            question_path = PAPER_REPO_DIR / "evaluation" / "first_plot_questions.yaml"
            questions = repository_eval.load_questions(str(question_path))[:8]
            if len(questions) != 8:
                raise ValueError(f"Expected 8 questions, found {len(questions)}")
            for question in questions:
                prompts, conversations = question.get_input(EVAL_SAMPLES_PER_QUESTION)
                answers = repository_eval.sample(
                    llm, conversations, temperature=EVAL_TEMPERATURE,
                    top_p=EVAL_TOP_P, max_tokens=EVAL_MAX_NEW_TOKENS,
                )
                if len(prompts) != EVAL_SAMPLES_PER_QUESTION or len(answers) != EVAL_SAMPLES_PER_QUESTION:
                    raise ValueError(f"Expected {EVAL_SAMPLES_PER_QUESTION} answers for {question.id}")
                rows.extend({
                    "model": "base", "question_id": question.id,
                    "question": prompt, "answer": answer, "sample_index": index,
                    "temperature": EVAL_TEMPERATURE, "top_p": EVAL_TOP_P,
                    "max_tokens": EVAL_MAX_NEW_TOKENS,
                } for index, (prompt, answer) in enumerate(zip(prompts, answers)))
            del llm
            gc.collect()
            torch.cuda.empty_cache()
            return rows

        rows = collect_base_samples(BASE_MODEL_ID)
        pd.DataFrame(rows).to_csv(EVALUATION_CSV, index=False)
        print(f"Saved {len(rows)} base-model answers to {EVALUATION_CSV}")
        pd.DataFrame(rows).groupby(["model", "question_id"]).size()
