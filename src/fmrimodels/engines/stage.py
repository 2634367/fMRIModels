"""Staging: run a streaming engine from the fast internal disk, keep its files on the big drive at rest.

AirLLM and colibri read the whole model from disk on every pass (every generated token, every batch of
hidden states). From a USB hard drive (~160 MB/s) that is slow; from the internal SSD it is many times
faster. `staged` copies an engine's working folder (AirLLM's split layers, colibri's converted model) from
its home on the big drive to `stage.dir` before the run, copies new or changed files back after it, and
deletes the fast copy (or keeps it, with stage.keep / --keep-staged, so the next run skips the copy; `fmm
unstage` frees it later). Each engine stages under its own subfolder, stage.dir/<engine>/. The Hugging Face
snapshot itself is never moved. Only the standard library is used.
"""
from __future__ import annotations

import os
import shutil
from contextlib import contextmanager
from pathlib import Path


def stage_root(cfg) -> Path:
    """stage.dir in config.yaml, default ~/.cache/fmm/stage (the home folder is on the internal disk)."""
    d = cfg.section("stage").get("dir")
    return Path(os.path.expanduser(str(d))) if d else Path.home() / ".cache" / "fmm" / "stage"


def enabled(cfg) -> bool:
    return bool(cfg.section("stage").get("enabled", False))


def keep(cfg) -> bool:
    """stage.keep: leave staged copies on the fast disk between runs (default False)."""
    return bool(cfg.section("stage").get("keep", False))


def copies(fast_root: Path) -> list[tuple[Path, int]]:
    """Staged copies under one engine's stage folder: (<models--org--repo>/<revision>, bytes)."""
    if not fast_root.is_dir():
        return []
    return [(d.relative_to(fast_root), tree_bytes(d))
            for repo in sorted(fast_root.glob("models--*")) if repo.is_dir()
            for d in sorted(repo.iterdir()) if d.is_dir()]


def tree_bytes(d: Path) -> int:
    """Bytes under `d`, following links (a linked file costs its full size once copied)."""
    if not d.exists():
        return 0
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


def _same(a: Path, b: Path) -> bool:
    sa, sb = a.stat(), b.stat()
    return sa.st_size == sb.st_size and int(sa.st_mtime) == int(sb.st_mtime)


def _sync(src: Path, dst: Path, skip_links_in_dst: bool) -> int:
    """Copy files under `src` that are missing or different under `dst` (following links in src).
    With skip_links_in_dst (copying back home), a name that is a link in `dst` is left alone, and a link in
    `src` is never copied: it points at files that already live elsewhere. Returns bytes copied."""
    n = 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        t = dst / f.relative_to(src)
        if skip_links_in_dst and (t.is_symlink() or f.is_symlink()):
            continue
        if t.exists() and _same(f, t):
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.is_symlink():
            t.unlink()
        shutil.copy2(f, t)
        n += f.stat().st_size
    return n


@contextmanager
def staged(home_root: Path, rel: Path, fast_root: Path, extra_bytes: int, min_free: int, keep: bool = False,
           log=print):
    """Yield a root to use instead of `home_root` for the folder `rel` under it, on the fast disk.

    extra_bytes: what the engine will still write there (a first split or conversion). Raises SystemExit
    when the fast disk would keep less than `min_free` bytes free."""
    home, fast = home_root / rel, fast_root / rel
    need = tree_bytes(home) + extra_bytes
    fast_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(fast_root).free + tree_bytes(fast)
    if free - need < min_free:
        raise SystemExit(f"staging needs ~{need / 1024**3:.1f} GB in {fast_root}, {free / 1024**3:.1f} GB free "
                         f"(keeps {min_free / 1024**3:.0f} GB free): run without --stage, or set stage.dir")
    if home.exists():
        n = _sync(home, fast, skip_links_in_dst=False)
        if n:
            log(f"staged {n / 1024**3:.1f} GB to {fast}")
    try:
        yield fast_root
    finally:
        if keep:
            n = _sync(fast, home, skip_links_in_dst=True) if fast.exists() else 0
            if n:
                log(f"copied {n / 1024**3:.1f} GB back to {home}")
            if fast.exists():
                log(f"kept the staged copy {fast} ({tree_bytes(fast) / 1024**3:.1f} GB; `fmm unstage` frees it)")
        else:
            release(home_root, rel, fast_root, log)


def release(home_root: Path, rel: Path, fast_root: Path, log=print) -> int:
    """Copy new or changed files of a staged copy back home, then delete it. Returns bytes freed."""
    home, fast = home_root / rel, fast_root / rel
    if not fast.exists():
        return 0
    n = _sync(fast, home, skip_links_in_dst=True)
    if n:
        log(f"copied {n / 1024**3:.1f} GB back to {home}")
    freed = sum(f.lstat().st_size for f in fast.rglob("*") if f.is_file() and not f.is_symlink())  # links free ~0
    shutil.rmtree(fast)
    for d in fast.parents:  # drop the now-empty models--org--repo folder
        if d == fast_root or any(d.iterdir()):
            break
        d.rmdir()
    log(f"removed the staged copy {fast}")
    return freed
