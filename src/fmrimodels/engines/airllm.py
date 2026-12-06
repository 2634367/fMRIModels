"""AirLLM engine (github.com/lyogavin/airllm): run a model bigger than memory one decoder layer at a time.

AirLLM splits the checkpoint once into one safetensors file per layer, builds the real transformers model on
the `meta` device, and hooks every layer to load its weights just before it runs and drop them after. The
forward pass is transformers' own, so hidden states are the same as a normal run (checked on Llama-3.2-1B:
identical on MPS). Every generated token re-reads every layer, so generation is slow; one forward pass for
hidden states is the cheap case.

On macOS, airllm's AutoModel always picks its MLX backend (Llama/Mistral only, text only, no hidden states).
We use its generic torch class instead, after swapping the module-global persister from the MLX one to the
safetensors one. Shards go to their own folder, never into the Hugging Face snapshot, and `delete_original`
stays False: True would delete the real files in the HF cache.
"""
from __future__ import annotations

import json
import os
import struct
import time
from importlib import util
from pathlib import Path

from .. import runner

# What AirLLMBaseModel streams: embedding, decoder layers, final norm (lm_head may be tied to the embedding).
NEEDED = ("model.embed_tokens.weight", "model.layers.0.", "model.norm.weight")


def installed() -> bool:
    return util.find_spec("airllm") is not None


def weight_names(path: Path) -> list[str]:
    """Tensor names in a snapshot's safetensors, read from the index or the file headers (no torch)."""
    idx = path / "model.safetensors.index.json"
    if idx.exists():
        return list(json.loads(idx.read_text()).get("weight_map", {}))
    names = []
    for f in sorted(path.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            names += [k for k in json.loads(fh.read(n)) if k != "__metadata__"]
    return names


def supported(path: Path) -> tuple[bool, str]:
    if runner.model_type(path) is None:
        return False, "no transformers model_type in config.json"
    names = weight_names(path)
    if not names:
        return False, "no safetensors weights"
    missing = [n for n in NEEDED if not any(w.startswith(n) for w in names)]
    if missing:
        return False, f"not the Llama-style layout airllm streams (missing {', '.join(missing)})"
    if not installed():
        return False, "airllm not installed: uv sync --extra run --extra lowmem"
    return True, ""


def root(cfg) -> Path:
    """Where split layers go: airllm.shards_dir, default an `airllm` folder beside the HF cache (on the same
    disk, following a symlinked cache)."""
    d = cfg.section("airllm").get("shards_dir")
    return Path(os.path.expanduser(str(d))) if d else cfg.cache_dir.resolve().parent / "airllm"


def shards_dir(root: Path, path: Path) -> Path:
    """<root>/<models--org--repo>/<revision>: one folder per snapshot, outside the HF cache."""
    return root / path.parent.parent.name / path.name


def split_done(root: Path, path: Path) -> bool:
    d = shards_dir(root, path) / "splitted_model"
    return (d / "model.norm.safetensors").exists()


def load(path: Path, root: Path, device: str, dtype):
    import airllm.persist.model_persister as mp
    from airllm.persist.safetensor_model_persister import SafetensorModelPersister

    mp.model_persister = SafetensorModelPersister()  # on darwin airllm would pick its MLX persister
    from airllm.airllm_base import AirLLMBaseModel

    out = shards_dir(root, path)
    out.mkdir(parents=True, exist_ok=True)
    return AirLLMBaseModel(str(path), device=device, dtype=dtype, layer_shards_saving_path=str(out),
                           delete_original=False, clean_memory_per_layer=False)


def smoke(path: str | Path, root: Path, device: str = "auto", dtype: str = "auto",
          prompt: str = "In my head I said", hidden: bool = False, max_new_tokens: int = 30) -> str:
    """Like runner.smoke, through AirLLM. Returns a report (text)."""
    import torch

    path = Path(path)
    device = runner.pick_device(device)
    dt = runner.pick_dtype(dtype, device)
    first = not split_done(root, path)
    t0 = time.time()
    model = load(path, root, device, dt)
    out = [f"loaded {runner.model_type(path)} via airllm on {device} ({str(dt).replace('torch.', '')}), "
           f"{len(model.layers)} streamed modules, in {time.time() - t0:.1f}s"
           + (f" (first run: split into {shards_dir(root, path)})" if first else "")]
    tok = model.tokenizer
    inputs = tok(prompt, return_tensors="pt").to(device)
    n_in = inputs["input_ids"].shape[-1]
    with torch.no_grad():
        if hidden:
            t0 = time.time()
            res = model(**inputs, output_hidden_states=True, use_cache=False)
            hs = getattr(res, "hidden_states", None)
            if hs is None:
                out.append("model returned no hidden_states")
            else:
                out.append(f"hidden_states: {len(hs)} tensors (embeddings + {len(hs) - 1} layers), "
                           f"each {tuple(hs[-1].shape)} for {n_in} tokens, in {time.time() - t0:.1f}s")
        else:
            pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            t0 = time.time()
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
            new = ids[0, n_in:]
            dt_s = time.time() - t0
            out.append(f"prompt: {prompt!r}")
            out.append(f"output: {tok.decode(new, skip_special_tokens=True)!r}")
            out.append(f"{len(new)} tokens in {dt_s:.1f}s ({len(new) / max(dt_s, 1e-9):.2f} tok/s)")
    return "\n".join(out)
