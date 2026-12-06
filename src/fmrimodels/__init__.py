"""fmrimodels: bootstrap the Inner Speech project's pretrained models (CLI: `fmm`).

Library use from other projects:
    from fmrimodels import model_path
    path = model_path("llama3b")          # local snapshot folder, downloaded on first use
    AutoModel.from_pretrained(path)
Kept import-light: this package is also shipped into Modal containers.
"""
from __future__ import annotations

__version__ = "0.1.0"


def model_path(name: str, download: bool = True, config: str | None = None):
    """Local folder of a configured model (by name or org/repo), downloading it if missing and `download`."""
    from . import config as C, hub

    cfg = C.load(config)
    C.apply_env(cfg)
    m = cfg.model(name)
    p = hub.local_path(cfg, m)
    if p is None:
        if not download:
            raise FileNotFoundError(f"{m.repo} is not downloaded; run: fmm download {m.name}")
        p = hub.download(cfg, m)
    return p
