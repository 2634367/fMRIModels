"""Load and validate config.yaml, the one file that configures fmm."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"
EXAMPLE_CONFIG = ROOT / "config.example.yaml"

DEFAULT_ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.jinja", "*.py",
                 "tokenizer*", "vocab*", "merges*"]
DEFAULT_IGNORE = ["original/*", "onnx/*", "*.onnx", "*.msgpack", "*.h5", "*.ot", "*.gguf", "*ggml*"]
ENGINES = ("auto", "transformers", "airllm", "colibri")


def _engine(value, where: str) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower()
    if v not in ENGINES:
        raise SystemExit(f"{where}: engine {value!r} is not one of {', '.join(ENGINES)}")
    return v


@dataclass
class Model:
    name: str
    repo: str
    role: str = ""
    download: bool = False
    revision: str | None = None
    allow_patterns: list[str] | None = None
    engine: str | None = None  # None = the config-wide engine


@dataclass
class Config:
    path: Path
    token: str | None
    user: str | None
    cache_dir: Path
    device: str = "auto"
    dtype: str = "auto"
    engine: str = "auto"  # how `fmm run` runs a model locally: see ENGINES
    max_download_gb: float = 200.0
    min_free_gb: float = 50.0
    allow_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOW))
    ignore_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_IGNORE))
    models: dict[str, Model] = field(default_factory=dict)
    raw: dict = field(default_factory=dict)  # the whole file; modal.py reads its own section

    def section(self, name: str) -> dict:
        return dict(self.raw.get(name) or {})

    def model(self, key: str) -> Model:
        """A configured model by name or repo id; an unconfigured `org/repo` is accepted as-is."""
        if key in self.models:
            return self.models[key]
        for m in self.models.values():
            if m.repo.lower() == key.lower():
                return m
        if "/" in key:
            return Model(name=key, repo=key)
        raise SystemExit(f"unknown model {key!r}: not a name in {self.path.name} and not an org/repo id")

    def by_repo(self) -> dict[str, Model]:
        return {m.repo.lower(): m for m in self.models.values()}


def config_path(path: str | os.PathLike | None = None) -> Path:
    return Path(path or os.environ.get("FMM_CONFIG") or DEFAULT_CONFIG).expanduser()


SECRET_KEY = re.compile(r"token|secret|password|api_key", re.I)


def _has_secret(node) -> bool:
    """True if any non-empty value in the parsed YAML sits under a key that names a secret."""
    if isinstance(node, dict):
        return any((SECRET_KEY.search(str(k)) and isinstance(v, str) and v.strip()) or _has_secret(v)
                   for k, v in node.items())
    if isinstance(node, list):
        return any(_has_secret(v) for v in node)
    return False


def _private(p: Path) -> None:
    if p.stat().st_mode & 0o077:
        raise SystemExit(f"{p} holds a token but is readable by others; run: chmod 600 {p}")


def load(path: str | os.PathLike | None = None) -> Config:
    p = config_path(path)
    if not p.exists():
        raise SystemExit(f"{p} missing: cp {EXAMPLE_CONFIG} {p} && chmod 600 {p}, then fill in hf.token")
    raw = yaml.safe_load(p.read_text()) or {}
    hf = raw.get("hf") or {}
    token = (hf.get("token") or "").strip() or None
    if _has_secret(raw):
        _private(p)
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    lim = raw.get("limits") or {}
    models = {}
    for name, spec in (raw.get("models") or {}).items():
        if isinstance(spec, str):
            spec = {"repo": spec}
        if not spec or not spec.get("repo"):
            raise SystemExit(f"{p}: model {name!r} has no repo")
        models[str(name)] = Model(name=str(name), repo=spec["repo"], role=spec.get("role") or "",
                                  download=bool(spec.get("download", False)), revision=spec.get("revision"),
                                  allow_patterns=spec.get("allow_patterns"),
                                  engine=_engine(spec.get("engine"), f"{p}: model {name!r}"))
    return Config(
        path=p, token=token, user=(hf.get("user") or "").strip() or None,
        cache_dir=Path(os.path.expanduser(str(raw.get("cache_dir") or "~/.cache/huggingface/hub"))),
        device=str(raw.get("device") or "auto"), dtype=str(raw.get("dtype") or "auto"),
        engine=_engine(raw.get("engine"), str(p)) or "auto",
        max_download_gb=float(lim.get("max_download_gb", 200)), min_free_gb=float(lim.get("min_free_gb", 50)),
        allow_patterns=list(raw.get("allow_patterns") or DEFAULT_ALLOW),
        ignore_patterns=list(raw.get("ignore_patterns") or DEFAULT_IGNORE),
        models=models, raw=raw)


def apply_env(cfg: Config) -> None:
    """Point every Hugging Face library at the configured cache and token."""
    os.environ["HF_HUB_CACHE"] = str(cfg.cache_dir)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if cfg.token:
        os.environ["HF_TOKEN"] = cfg.token


def short_name(repo: str, taken: set[str]) -> str:
    """A command-line name for a repo: lowercase last path part, unique among `taken`."""
    base = re.sub(r"[^a-z0-9]+", "-", repo.split("/")[-1].lower()).strip("-") or "model"
    name, i = base, 2
    while name in taken:
        name, i = f"{base}-{i}", i + 1
    return name


def append_models(path: Path, repos: list[str], note: str) -> list[str]:
    """Append repos to the end of config.yaml as text (keeps comments). `models:` must be the last section.
    Re-parses afterwards and restores the old text if the result does not load as intended."""
    old = path.read_text()
    cfg = load(path)
    taken = set(cfg.models)
    lines, names = [f"  # {note}"], []
    for r in repos:
        n = short_name(r, taken)
        taken.add(n)
        names.append(n)
        lines += [f"  {n}:", f"    repo: {r}", "    role: liked on Hugging Face", "    download: false"]
    path.write_text(old.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
    try:
        new = load(path)
        if not all(n in new.models for n in names):
            raise ValueError("models: is not the last section")
    except BaseException as e:
        path.write_text(old)
        raise SystemExit(f"could not append to {path} ({e}); keep `models:` as the last section") from None
    return names
