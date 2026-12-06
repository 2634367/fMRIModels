"""Hugging Face hub calls: who am I, liked repos, sizes, access, downloads and the local cache."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from .config import Config, Model


def _api(cfg: Config):
    from huggingface_hub import HfApi

    return HfApi(token=cfg.token)


def whoami(cfg: Config) -> str:
    return _api(cfg).whoami()["name"]


def liked(cfg: Config, user: str | None = None) -> dict[str, list[str]]:
    """Liked repos of `user` (default hf.user, else the token's owner), by type."""
    user = user or cfg.user or whoami(cfg)
    likes = _api(cfg).list_liked_repos(user)
    return {"user": user, "models": list(likes.models), "datasets": list(likes.datasets), "spaces": list(likes.spaces)}


def _match(name: str, patterns: list[str]) -> bool:
    return any(fnmatch(name, p) or fnmatch(name, p + "*" if p.endswith("/") else p) for p in patterns)


def patterns(cfg: Config, m: Model, files: list[str] | None = None) -> tuple[list[str], list[str]]:
    """(allow, ignore) for a model. A repo without safetensors also gets *.bin, *.pt, *.pth (old PyTorch
    checkpoints and CTranslate2)."""
    allow = list(m.allow_patterns or cfg.allow_patterns)
    if files is not None and "*" not in allow and not any(f.endswith(".safetensors") for f in files):
        allow += ["*.bin", "*.pt", "*.pth"]
    ignore = [] if "*" in allow else list(cfg.ignore_patterns)
    return allow, ignore


def selected(files: list[str], allow: list[str], ignore: list[str]) -> list[str]:
    return [f for f in files if _match(f, allow) and not _match(f, ignore)]


@dataclass
class RemoteInfo:
    repo: str
    task: str | None
    gated: str | bool | None
    license: str | None
    params: int | None          # from safetensors metadata, if published
    files: list[tuple[str, int]]  # the files fmm would download, with sizes
    error: str | None = None

    @property
    def size(self) -> int:
        return sum(s for _, s in self.files)


def remote(cfg: Config, m: Model) -> RemoteInfo:
    try:
        info = _api(cfg).model_info(m.repo, revision=m.revision, files_metadata=True)
    except Exception as e:  # missing repo, no network, private repo...
        return RemoteInfo(m.repo, None, None, None, None, [], error=type(e).__name__)
    sizes = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    allow, ignore = patterns(cfg, m, list(sizes))
    files = [(f, sizes[f]) for f in selected(list(sizes), allow, ignore)]
    card = info.card_data.to_dict() if info.card_data else {}
    st = getattr(info, "safetensors", None)
    return RemoteInfo(m.repo, info.pipeline_tag, info.gated, card.get("license"), getattr(st, "total", None), files)


def remote_many(cfg: Config, models: list[Model], threads: int = 8) -> list[RemoteInfo]:
    """remote() for many models in parallel, in order."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(lambda m: remote(cfg, m), models))


def access(cfg: Config, repo: str) -> str:
    """'ok', 'gated: no access', 'no token' or an error name."""
    from huggingface_hub import auth_check
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    try:
        auth_check(repo, token=cfg.token)
        return "ok"
    except GatedRepoError:
        return "gated: request access on huggingface.co" if cfg.token else "gated: no token"
    except RepositoryNotFoundError:
        return "not found"
    except Exception as e:
        return type(e).__name__


def local(cfg: Config) -> dict[str, int]:
    """repo id (lowercase) -> bytes on disk, for model repos in the cache."""
    from huggingface_hub import scan_cache_dir

    if not cfg.cache_dir.exists():
        return {}
    return {r.repo_id.lower(): r.size_on_disk for r in scan_cache_dir(cfg.cache_dir).repos if r.repo_type == "model"}


def local_path(cfg: Config, m: Model) -> Path | None:
    """Snapshot folder of a downloaded model, or None."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(m.repo, revision=m.revision, cache_dir=cfg.cache_dir, local_files_only=True))
    except Exception:
        pass
    # Newer huggingface_hub calls a snapshot "incomplete" when files our allow/ignore patterns skipped
    # (README.md, LICENSE...) are missing. Find the folder from the cache's own refs instead.
    repo_dir = cfg.cache_dir / f"models--{m.repo.replace('/', '--')}"
    rev = m.revision or "main"
    ref = repo_dir / "refs" / rev
    commit = ref.read_text().strip() if ref.exists() else rev
    snap = repo_dir / "snapshots" / commit
    return snap if (snap / "config.json").exists() or any(snap.glob("*.safetensors")) else None


def repo_files(cfg: Config, m: Model) -> list[str]:
    return list(_api(cfg).list_repo_files(m.repo, revision=m.revision))


def download(cfg: Config, m: Model, files: list[str] | None = None) -> Path:
    """Fetch a model into the local cache. `files` = the repo's full file list, if already known."""
    from huggingface_hub import snapshot_download

    allow, ignore = patterns(cfg, m, files if files is not None else repo_files(cfg, m))
    return Path(snapshot_download(m.repo, revision=m.revision, cache_dir=cfg.cache_dir, token=cfg.token,
                                  allow_patterns=allow, ignore_patterns=ignore))


def remove(cfg: Config, m: Model) -> int:
    """Delete every cached revision of a model; returns bytes freed."""
    from huggingface_hub import scan_cache_dir

    for r in scan_cache_dir(cfg.cache_dir).repos:
        if r.repo_type == "model" and r.repo_id.lower() == m.repo.lower():
            strategy = scan_cache_dir(cfg.cache_dir).delete_revisions(*(rev.commit_hash for rev in r.revisions))
            strategy.execute()
            return strategy.expected_freed_size
    return 0


def free_bytes(path: Path) -> int:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free
