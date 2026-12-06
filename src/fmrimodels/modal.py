"""Modal (modal.com) backend for `--modal`. Weights live as plain folders in a persistent Volume mounted at
/models (/models/<org>/<name>; network volumes do not keep the Hugging Face cache's symlinks reliably), so each
model downloads once. Runs use a GPU container with the same runner.smoke as locally.
Settings: the `modal:` section of config.yaml. The Modal SDK is imported only inside functions."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import hub
from .config import Config, Model

MOUNT = "/models"
# serialized functions need the same Python minor version remotely as locally
PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"
PACKAGES = ["torch>=2.4", "transformers>=4.50", "accelerate>=1.0", "huggingface_hub>=0.30", "hf_xet",
            "sentencepiece>=0.2", "protobuf>=4", "pyyaml>=6.0"]


@dataclass
class Settings:
    token_id: str = ""
    token_secret: str = ""
    environment: str | None = None
    app_name: str = "fmm"
    volume: str = "fmm-models"
    gpu: str = "H100"
    timeout_s: int = 3600


def settings(cfg: Config) -> Settings:
    raw = cfg.section("modal")
    return Settings(**{k: v for k, v in raw.items() if k in Settings.__dataclass_fields__ and v is not None})


def _sdk(cfg: Config):
    """Hand the token to the Modal client (it reads the environment on import) and import it."""
    s = settings(cfg)
    if s.token_id and s.token_secret:
        os.environ["MODAL_TOKEN_ID"], os.environ["MODAL_TOKEN_SECRET"] = s.token_id, s.token_secret
    elif not os.path.exists(os.path.expanduser("~/.modal.toml")):
        raise SystemExit(f"no Modal token: fill modal.token_id / token_secret in {cfg.path}, or run `uv run modal setup`")
    if s.environment:
        os.environ["MODAL_ENVIRONMENT"] = s.environment
    try:
        import modal
    except ImportError:
        raise SystemExit("modal is not installed: uv sync --extra modal") from None
    return modal, s


def _volume(cfg: Config):
    modal, s = _sdk(cfg)
    return modal.Volume.from_name(s.volume, create_if_missing=True), s


def check(cfg: Config) -> str:
    vol, s = _volume(cfg)
    import modal

    n = len(list(vol.listdir("/")))
    return f"ok (modal {modal.__version__}, volume {s.volume!r}: {n} top-level entries, default gpu {s.gpu})"


def where(cfg: Config) -> str:
    return f"Modal volume {settings(cfg).volume!r}"


def sizes_by_repo(entries) -> dict[str, int]:
    """Sum (path, size) pairs of a recursive listing laid out as /<org>/<name>/... into lowercase repo id -> bytes."""
    out: dict[str, int] = {}
    for path, n in entries:
        parts = path.strip("/").split("/")
        if len(parts) >= 3 and not parts[0].startswith(".") and ".cache" not in parts:
            key = f"{parts[0]}/{parts[1]}".lower()
            out[key] = out.get(key, 0) + (n or 0)
    return out


def stored(cfg: Config) -> dict[str, int]:
    """What the volume holds. Reads the listing; starts no container."""
    vol, _ = _volume(cfg)
    return sizes_by_repo((e.path, e.size) for e in vol.listdir("/", recursive=True))


# ---- these two run inside the container (pickled by reference to this module)

def _download(volume: str, repo: str, revision, allow, ignore) -> str:
    import modal
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, revision=revision, local_dir=f"{MOUNT}/{repo}", allow_patterns=allow,
                             ignore_patterns=ignore)
    modal.Volume.from_name(volume).commit()
    return path


def _run(volume: str, repo: str, revision, allow, ignore, prompt, hidden, max_new_tokens, dtype) -> str:
    import torch

    from fmrimodels import runner

    note = ""
    if not (Path(MOUNT) / repo / "config.json").exists():  # not in the volume yet (GPU time is billed meanwhile)
        _download(volume, repo, revision, allow, ignore)
        note = "(downloaded into the volume during this run; `fmm download --modal` first saves GPU time)\n"
    gpus = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())) or "none"
    return note + f"GPU: {gpus}\n" + runner.smoke(f"{MOUNT}/{repo}", "auto", dtype, prompt, hidden, max_new_tokens)


# ----

def _app(cfg: Config, suffix: str):
    modal, s = _sdk(cfg)
    image = (modal.Image.debian_slim(python_version=PYTHON).pip_install(*PACKAGES)
             .env({"HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
             .add_local_python_source("fmrimodels"))
    secret = modal.Secret.from_dict({"HF_TOKEN": cfg.token} if cfg.token else {})
    vol = modal.Volume.from_name(s.volume, create_if_missing=True)
    kw = dict(image=image, volumes={MOUNT: vol}, secrets=[secret], serialized=True)
    return modal, s, modal.App(f"{s.app_name}-{suffix}"), kw


def download(cfg: Config, m: Model, files: list[str] | None = None) -> str:
    """Fetch a model into the volume from a CPU container (no GPU billed). `files` = the repo's file list."""
    allow, ignore = hub.patterns(cfg, m, files if files is not None else hub.repo_files(cfg, m))
    modal, s, app, kw = _app(cfg, "download")
    fn = app.function(timeout=min(s.timeout_s * 4, 86400), cpu=2, memory=4096, **kw)(_download)
    with modal.enable_output(), app.run():
        return fn.remote(s.volume, m.repo, m.revision, allow, ignore)


def run(cfg: Config, m: Model, gpu: str | None, prompt: str, hidden: bool, max_new_tokens: int,
        files: list[str] | None = None) -> str:
    """Run runner.smoke on a Modal GPU (`gpu` or modal.gpu) and return its report."""
    allow, ignore = hub.patterns(cfg, m, files if files is not None else hub.repo_files(cfg, m))
    modal, s, app, kw = _app(cfg, "run")
    fn = app.function(gpu=gpu or s.gpu, timeout=s.timeout_s, **kw)(_run)
    with modal.enable_output(), app.run():
        return fn.remote(s.volume, m.repo, m.revision, allow, ignore, prompt, hidden, max_new_tokens, cfg.dtype)
