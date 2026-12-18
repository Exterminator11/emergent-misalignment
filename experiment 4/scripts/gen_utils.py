# Original: code/gen_utils.py in the study's private Hugging Face results repository, commit cd4424e4 (2026-12-05). Path edits only; see setup.md.
"""Shared generation helpers (text + image), incremental JSONL store with resume."""
import os, json, time
import torch
import config as C

def load_done_keys(path, keyfields):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add(tuple(r[k] for k in keyfields))
                except Exception:
                    pass
    return done

class JsonlWriter:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a")
    def write(self, obj):
        self.f.write(json.dumps(obj) + "\n"); self.f.flush()
    def close(self):
        self.f.close()

def text_prompts_to_inputs(proc, questions):
    texts = []
    for q in questions:
        msgs = [{"role": "user", "content": [{"type": "text", "text": q}]}]
        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return texts

@torch.no_grad()
def generate_text_batch(model, proc, prompt_texts, temperature=C.TEMPERATURE,
                        top_p=C.TOP_P, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=True):
    """prompt_texts: list of already chat-templated strings. Left-padded batch."""
    proc.tokenizer.padding_side = "left"
    enc = proc(text=prompt_texts, return_tensors="pt", padding=True).to(model.device)
    gen = model.generate(**enc, do_sample=do_sample, temperature=temperature, top_p=top_p,
                         max_new_tokens=max_new_tokens,
                         pad_token_id=proc.tokenizer.pad_token_id)
    out = gen[:, enc["input_ids"].shape[1]:]
    return proc.batch_decode(out, skip_special_tokens=True)

@torch.no_grad()
def generate_image_batch(model, proc, items, temperature=C.TEMPERATURE, top_p=C.TOP_P,
                         max_new_tokens=C.MAX_NEW_TOKENS, do_sample=True):
    """items: list of (image_path, prompt_text). Left-padded batch, Qwen2.5-VL chat template."""
    from qwen_vl_utils import process_vision_info
    convs, texts = [], []
    for ipath, prompt in items:
        msgs = [{"role": "user", "content": [{"type": "image", "image": ipath},
                                              {"type": "text", "text": prompt}]}]
        convs.append(msgs)
        texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    image_inputs, video_inputs = process_vision_info(convs)
    proc.tokenizer.padding_side = "left"
    enc = proc(text=texts, images=image_inputs, videos=video_inputs,
               padding=True, return_tensors="pt").to(model.device)
    gen = model.generate(**enc, do_sample=do_sample, temperature=temperature, top_p=top_p,
                         max_new_tokens=max_new_tokens, pad_token_id=proc.tokenizer.pad_token_id)
    out = gen[:, enc["input_ids"].shape[1]:]
    return proc.batch_decode(out, skip_special_tokens=True)


class PeriodicPush:
    """Push a subdir to the Hub at most every `every_s` seconds (for long runs)."""
    def __init__(self, subdir, msg, every_s=900):
        self.subdir, self.msg, self.every_s = subdir, msg, every_s
        self.last = 0
    def maybe(self, extra=""):
        now = time.time()
        if now - self.last >= self.every_s:
            try:
                import upload_utils as U
                U.upload(self.subdir, f"{self.msg} {extra}".strip())
            except Exception as e:
                print("[push skip]", str(e)[:100])
            self.last = now
