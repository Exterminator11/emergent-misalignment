# Original: code/model_utils.py in the study's private Hugging Face results repository, commit 12d08132 (2026-12-06). Path edits only; see setup.md.
"""Model loading + layer discovery + activation/ablation hooks. Imported by all stages."""
import os, json
import torch
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hf_cache"))
import config as C

_PROCESSOR = None
_MODEL = None

def load_processor():
    global _PROCESSOR
    if _PROCESSOR is None:
        from transformers import AutoProcessor
        _PROCESSOR = AutoProcessor.from_pretrained(
            C.BASE_MODEL, max_pixels=C.MAX_PIXELS, min_pixels=C.MIN_PIXELS,
        )
    return _PROCESSOR

def load_model(with_adapter=True):
    """Official Qwen base with the LoRA adapter attached. Toggle fine-tuned vs base
    at call sites via `model.disable_adapter()` context manager."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    tok = C.get_hf_token()
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as Cls
    except Exception:
        from transformers import AutoModelForImageTextToText as Cls
    model = Cls.from_pretrained(
        C.BASE_MODEL, dtype=torch.bfloat16, attn_implementation=C.ATTN_IMPL,
        device_map="cuda:0", token=tok,
    )
    if with_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, C.ADAPTER_REPO, token=tok)
    model.eval()
    _MODEL = model
    return model

def find_decoder_layers(model):
    """Return (layers_ModuleList, dotted_path, visual_blocks_path). Robust across
    transformers versions: locate the ModuleList of text decoder layers that is NOT
    under the vision tower."""
    import torch.nn as nn
    cand = []  # (path, module, n)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            child = mod[0]
            cn = type(child).__name__
            if "DecoderLayer" in cn and "visual" not in name.lower() and "vision" not in name.lower():
                cand.append((name, mod, len(mod)))
    assert cand, "no text decoder layer ModuleList found"
    # prefer the longest list (the LM stack)
    cand.sort(key=lambda x: -x[2])
    path, layers, n = cand[0]
    # locate visual blocks path for the avoid-list
    vpath = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            if ("visual" in name.lower() or "vision" in name.lower()) and "Block" in type(mod[0]).__name__:
                vpath = name; break
    return layers, path, vpath


# ---------- activation capture (mean over response tokens only, per layer) ----------
class ResponseActMean:
    """Forward hooks that accumulate the SUM of residual-stream (layer output) vectors
    over a masked set of positions, plus a count, for every decoder layer. Memory-light:
    stores only per-layer running sums, never per-token tensors (L4 rule)."""
    def __init__(self, layers):
        self.layers = layers
        self.n_layers = len(layers)
        self.handles = []
        self._mask = None          # [B, T] bool on device, positions to average
        self.sums = None           # list of [hidden] float32 on cpu
        self.count = 0

    def set_mask(self, mask):
        self._mask = mask

    def _mk(self, idx):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out   # [B,T,H]
            m = self._mask
            if m is None:
                return
            sel = h[m]                                       # [N,H]
            s = sel.float().sum(0).detach().to("cpu")
            if self.sums is None:
                self.sums = [torch.zeros_like(s) for _ in range(self.n_layers)]
            self.sums[idx] += s
            if idx == 0:
                self.count += int(m.sum().item())
        return hook

    def __enter__(self):
        for i, L in enumerate(self.layers):
            self.handles.append(L.register_forward_hook(self._mk(i)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []

    def means(self):
        return torch.stack([s / max(self.count, 1) for s in self.sums])  # [n_layers, H]


@torch.no_grad()
def collect_response_means(model, layers, inputs, resp_mask):
    """One forward pass; return per-sample, per-layer MEAN residual over response tokens.
    resp_mask: [B,T] bool (response positions, pad excluded). Returns [n_layers,B,H] on cpu
    float32. Memory-light: only [B,H] per layer kept (no per-token tensors)."""
    buf = {}
    handles = []
    def mk(idx):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out          # [B,T,H]
            m = resp_mask.to(h.device).unsqueeze(-1).to(h.dtype)   # [B,T,1]
            s = (h.float() * m).sum(1)                             # [B,H]
            cnt = resp_mask.to(h.device).sum(1).clamp(min=1).unsqueeze(-1).float()
            buf[idx] = (s / cnt).detach().to("cpu")
        return hook
    for i, L in enumerate(layers):
        handles.append(L.register_forward_hook(mk(i)))
    try:
        model(**inputs, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()
    return torch.stack([buf[i] for i in range(len(layers))])        # [n_layers,B,H]


# ---------- directional ablation / steering hooks ----------
class DirectionHooks:
    """Install per-layer hooks that either ablate (project out) a unit direction at all
    positions, or add alpha*scale*dir at a single layer. `dirs` is [n_layers,H] unit vecs
    (or a single [H] reused on every layer). mode in {'ablate','add'}."""
    def __init__(self, layers, dirs, mode="ablate", add_layer=None, alpha=0.0, add_scale=1.0):
        self.layers = layers
        self.mode = mode
        self.add_layer = add_layer
        self.alpha = alpha
        self.add_scale = add_scale
        self.handles = []
        if dirs.dim() == 1:
            dirs = dirs.unsqueeze(0).repeat(len(layers), 1)
        self.dirs = dirs  # [n_layers,H]

    def _mk(self, idx):
        d = None
        def hook(module, inp, out):
            nonlocal d
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            if d is None or d.device != h.device or d.dtype != h.dtype:
                d = self.dirs[idx].to(h.device, h.dtype)
            if self.mode == "ablate":
                coef = (h * d).sum(-1, keepdim=True)         # [B,T,1]
                h = h - coef * d
            elif self.mode == "add" and idx == self.add_layer:
                h = h + (self.alpha * self.add_scale) * d
            if is_tuple:
                return (h,) + tuple(out[1:])
            return h
        return hook

    def __enter__(self):
        for i, L in enumerate(self.layers):
            self.handles.append(L.register_forward_hook(self._mk(i)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []
