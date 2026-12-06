"""Load a downloaded model and run it once. Imported locally and inside Modal containers, so it depends only on
the standard library at import time (torch and transformers are imported inside functions)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

GB = 1024**3


def system_ram() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(pref: str, device: str):
    import torch

    if pref != "auto":
        return getattr(torch, pref)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16  # native bf16: Ampere+
    if device == "mps":
        return torch.float16
    return torch.float32


def memory_budget(device: str) -> int:
    """Bytes a model's weights may take on this device."""
    if device == "cuda":
        import torch

        return sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count()))
    if device == "mps":
        return int(system_ram() * 0.70)  # MPS can use roughly this much of unified memory
    return int(system_ram() * 0.80)


def weights_bytes(path: Path) -> int:
    exts = (".safetensors", ".bin", ".pt", ".pth")
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and f.name.endswith(exts))


def model_type(path: Path) -> str | None:
    cfg = path / "config.json"
    if not cfg.exists():
        return None
    try:
        return json.loads(cfg.read_text()).get("model_type")
    except (ValueError, AttributeError):
        return None


def _load(path: Path, device: str, dtype):
    import transformers as tf

    major, minor = (int(x) for x in tf.__version__.split(".")[:2])
    kw = {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}  # renamed in 4.56
    if device == "cuda":
        kw["device_map"] = "auto"
    errors = []
    try:
        archs = json.loads((path / "config.json").read_text()).get("architectures") or []
    except ValueError:
        archs = []
    # The class named in config.json first (exact head), then the generic auto classes.
    for cls in [*archs[:1], "AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForSpeechSeq2Seq",
                "AutoModel"]:
        auto = getattr(tf, cls, None)
        if auto is None:
            continue
        try:
            model = auto.from_pretrained(path, **kw)
        except (ValueError, KeyError) as e:  # this config is not registered for this auto class
            errors.append(f"{cls}: {str(e).splitlines()[0][:120]}")
            continue
        if device != "cuda":
            model = model.to(device)
        return model.eval(), cls
    raise RuntimeError("no transformers auto class could load it:\n  " + "\n  ".join(errors))


def _tokenizer(path: Path):
    from transformers import AutoProcessor, AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(path)
    except Exception:
        proc = AutoProcessor.from_pretrained(path)
        return getattr(proc, "tokenizer", proc)


def smoke(path: str | Path, device: str = "auto", dtype: str = "auto", prompt: str = "In my head I said",
          hidden: bool = False, max_new_tokens: int = 30) -> str:
    """Load the model at `path` and run it once. Returns a report (text)."""
    path = Path(path)
    out = []
    mt = model_type(path)
    if mt is None:
        return ("no transformers model_type in config.json: this repo is not loadable with transformers "
                "(e.g. Kokoro TTS uses the `kokoro` package, faster-whisper uses CTranslate2). Downloaded files are at:\n"
                f"  {path}")
    import torch

    device = pick_device(device)
    dt = pick_dtype(dtype, device)
    t0 = time.time()
    model, cls = _load(path, device, dt)
    n = sum(p.numel() for p in model.parameters())
    out.append(f"loaded {mt} via {cls} on {device} ({str(dt).replace('torch.', '')}): {n / 1e9:.3f}B params "
               f"in {time.time() - t0:.1f}s")
    if getattr(model, "main_input_name", "input_ids") != "input_ids":
        out.append(f"takes {model.main_input_name}, not text: loaded only (no prompt test)")
        return "\n".join(out)
    tok = _tokenizer(path)
    first = next(model.parameters()).device
    inputs = tok(prompt, return_tensors="pt").to(first)
    with torch.no_grad():
        if hidden:
            res = model(**inputs, output_hidden_states=True)
            hs = getattr(res, "hidden_states", None)
            if hs is None:
                out.append("model returned no hidden_states")
            else:
                out.append(f"hidden_states: {len(hs)} tensors (embeddings + {len(hs) - 1} layers), "
                           f"each {tuple(hs[-1].shape)} for {inputs['input_ids'].shape[-1]} tokens")
        elif hasattr(model, "generate"):
            pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            t0 = time.time()
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
            new = ids[0, inputs["input_ids"].shape[-1]:]
            dt_s = time.time() - t0
            out.append(f"prompt: {prompt!r}")
            out.append(f"output: {tok.decode(new, skip_special_tokens=True)!r}")
            out.append(f"{len(new)} tokens in {dt_s:.1f}s ({len(new) / max(dt_s, 1e-9):.1f} tok/s)")
        else:
            res = model(**inputs)
            out.append(f"forward pass ok: {type(res).__name__}")
    return "\n".join(out)
