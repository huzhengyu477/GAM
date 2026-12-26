"""FlashAttention-3 (H100 / Hopper) or FlashAttention-2 (A100 / Ampere) for the six
bidirectional full-attention layers of the Qwen3.5 language model.

The original run used PyTorch SDPA with its built-in flash kernel
(``vtg.efficient_sdpa.flash_key_padding_attention``).  Those layers attend over every visual
token of a video (up to ~384k here), so they are most of the training time.  This module
swaps only the kernel; the attention itself is unchanged:

* same inputs, same ``1/sqrt(head_dim)`` scale, non-causal, grouped KV heads (8 query / 2 KV);
* same key-padding handling as the original: padded KEYS are removed per sample, queries keep
  their positions;
* only ``Qwen3_5Attention`` (language model) is rerouted.  The vision tower calls the same
  registry entry and stays on its stock path, as when the original feature cache was made;
* anything this path does not cover (CPU, causal, dropout, float32, additive masks) falls
  through to the previously registered function.

``install`` runs a numerical self-check against the previous SDPA path on every rank
(outputs and gradients, with and without padding) and refuses to continue if they disagree,
so a silent layout / scale / GQA mismatch cannot train a different model.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import platform
import sys
from pathlib import Path

import torch

FLASH_BUILDS = {
    "fa2": ("flash-attn2", "c3f3c93a4a39e3d2cf49c13eac49229bc726ea13"),
    "fa3": ("flash-attn3", "e29f138fc363b396e5d2706c8a5f6fa7d36f41e0"),
}
SELF_CHECK_TOLERANCE = 3e-2  # relative L2; BF16 kernels agree to ~1e-2


def resolve_kind(requested: str | None, device) -> str | None:
    """'auto' -> fa3 on Hopper (sm90), fa2 on Ampere (sm80), else None (keep SDPA)."""
    kind = (requested or "sdpa").strip().lower()
    if kind in ("", "0", "off", "none", "sdpa"):
        return None
    if kind == "auto":
        major = torch.cuda.get_device_capability(device)[0]
        return {9: "fa3", 8: "fa2"}.get(major)
    if kind not in ("fa3", "fa2"):
        raise ValueError(f"attention backend must be auto, fa3, fa2 or sdpa, got {requested!r}")
    return kind


def training_attention(requested: str | None, devices, *, download=False) -> str:
    """Training defaults to auto. Only the launcher may populate the Hub cache."""
    if requested not in (None, "auto"):
        return requested
    kinds = {resolve_kind("auto", d) for d in devices}
    if len(kinds) != 1 or None in kinds:
        return "sdpa"
    kind = kinds.pop()
    try:
        _load(kind, download=download)
    except (OSError, ImportError) as exc:
        logging.warning("%s unavailable, using SDPA: %s", kind.upper(), exc)
        return "sdpa"
    return kind


def _load(kind: str, *, download=False):
    """Reuse an installed FA2 or load the pinned build matching this torch and CUDA."""
    override = os.environ.get(f"VTG_{kind.upper()}_KERNEL_DIR")
    if kind == "fa2" and not override:
        try:
            from flash_attn import flash_attn_func, __version__

            return flash_attn_func, f"flash_attn {__version__}"
        except (ImportError, OSError):
            pass

    from huggingface_hub import constants, snapshot_download

    kernel, revision = FLASH_BUILDS[kind]
    repo = f"kernels-community/{kernel}"
    cache = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    root = Path(override).expanduser() if override else cache / "snapshots" / revision
    major, minor = torch.__version__.split(".")[:2]
    abi = "cxx11" if torch.compiled_with_cxx11_abi() else "cxx98"
    cuda = torch.version.cuda.replace(".", "")
    variant = root / "build" / f"torch{major}{minor}-{abi}-cu{cuda}-{platform.machine()}-{sys.platform}"
    init = variant / "__init__.py"
    module_name = kernel.replace("-", "_")

    def ready():
        return init.is_file() and any(variant.glob(f"_{module_name}_*.so"))

    if download and not override and not constants.HF_HUB_OFFLINE and not ready():
        try:
            snapshot_download(repo, revision=revision, allow_patterns=f"build/{variant.name}/*", token=False)
        except Exception as exc:
            raise OSError(f"Cannot fetch {repo} for {variant.name} ({type(exc).__name__})") from exc
    if not ready():
        raise FileNotFoundError(f"No {kernel} build for this torch/CUDA under {variant}")
    name = f"vtg_{module_name}_" + variant.name.replace("-", "_")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, init)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].flash_attn_func, str(variant)


def make_attention(flash_attn_func, previous, text_attention_class):
    def flash_full_attention(module, query, key, value, attention_mask,
                             dropout=0., scaling=None, is_causal=None, **kwargs):
        if (not isinstance(module, text_attention_class) or query.device.type != "cuda"
                or dropout != 0. or is_causal is not False
                or query.dtype not in (torch.bfloat16, torch.float16)
                or not (attention_mask is None
                        or (attention_mask.dtype == torch.bool and attention_mask.ndim == 4
                            and attention_mask.shape[1:3] == (1, 1)))):
            return previous(module, query, key, value, attention_mask,
                            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
        # [B, heads, L, D] -> [B, L, heads, D]; KV keep their fewer heads (native GQA).
        q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        if attention_mask is None or bool(attention_mask.all()):
            output = flash_attn_func(q, k, v, softmax_scale=scaling, causal=False)
        else:
            # One sample at a time with its padded keys removed (exact; same rule as the
            # original SDPA path). unbind has one stack backward.
            results = []
            for qi, ki, vi, mask in zip(q.unbind(0), k.unbind(0), v.unbind(0), attention_mask.unbind(0)):
                valid = mask[0, 0].nonzero().flatten()
                if valid.numel() != ki.shape[0]:
                    ki, vi = ki.index_select(0, valid), vi.index_select(0, valid)
                results.append(flash_attn_func(qi.unsqueeze(0), ki.unsqueeze(0), vi.unsqueeze(0),
                                               softmax_scale=scaling, causal=False))
            output = torch.cat(results)
        return output.contiguous(), None

    return flash_full_attention


def self_check(new, reference, module, device) -> dict:
    """Outputs and gradients of ``new`` vs the SDPA ``reference`` on random BF16 inputs."""
    heads = int(module.config.num_attention_heads)
    kv_heads = int(module.config.num_key_value_heads)
    dim = int(module.head_dim)
    length, batch = 3000, 2  # > 2048: the reference takes its own flash path
    generator = torch.Generator(device="cpu").manual_seed(20260720)

    def draw(*shape):
        return torch.randn(*shape, generator=generator).to(device=device, dtype=torch.bfloat16)

    base = [draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)]
    weight = draw(batch, length, heads, dim).float()
    padded = torch.ones(batch, 1, 1, length, dtype=torch.bool, device=device)
    padded[1, 0, 0, 1000:1500] = False  # padding in the middle, like video pad before the text
    report = {}
    for name, mask in (("no_padding", None), ("key_padding", padded)):
        values = {}
        for label, function in (("new", new), ("reference", reference)):
            inputs = [x.clone().requires_grad_(True) for x in base]
            with torch.enable_grad():
                output, _ = function(module, *inputs, mask, dropout=0., scaling=module.scaling, is_causal=False)
                (output.float() * weight).sum().backward()
            values[label] = [output.detach().float()] + [x.grad.float() for x in inputs]
        for part, a, b in zip(("output", "grad_q", "grad_k", "grad_v"), values["new"], values["reference"]):
            if a.shape != b.shape:
                raise RuntimeError(f"attention self-check: {part} shape {tuple(a.shape)} vs {tuple(b.shape)}")
            report[f"{name}.{part}"] = float((a - b).norm() / b.norm().clamp_min(1e-12))
    return report


def install(requested: str | None, device, model, logger: logging.Logger | None = None) -> dict:
    """Register the flash kernel for the language-model full attention. Returns a report."""
    kind = resolve_kind(requested, device)
    if kind is None:
        return {"backend": "sdpa (PyTorch flash kernel, original path)", "requested": requested}
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    name = model.backbone.model.language_model.config._attn_implementation
    if name != "sdpa":
        raise ValueError(f"expected attention_implementation 'sdpa', got {name!r}")
    previous = ALL_ATTENTION_FUNCTIONS[name]
    if getattr(previous, "_vtg_flash_kind", None) == kind:
        return previous._vtg_report
    flash_attn_func, source = _load(kind)
    function = make_attention(flash_attn_func, previous, qwen.Qwen3_5Attention)
    module = next(m for m in model.backbone.model.language_model.modules() if isinstance(m, qwen.Qwen3_5Attention))
    errors = self_check(function, previous, module, device)
    worst = max(errors.values())
    report = {"backend": kind, "source": source, "requested": requested, "self_check_relative_l2": errors,
              "self_check_tolerance": SELF_CHECK_TOLERANCE, "gpu": torch.cuda.get_device_name(device)}
    if not all(error < SELF_CHECK_TOLERANCE for error in errors.values()):
        raise RuntimeError(f"{kind} disagrees with the SDPA reference: {errors}")
    function._vtg_flash_kind = kind
    function._vtg_report = report
    ALL_ATTENTION_FUNCTIONS.register(name, function)
    if logger is not None:
        logger.info("full attention -> %s (%s); self-check max relative L2 %.2e", kind, source, worst)
    return report
