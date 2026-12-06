"""`fmm`: list liked models, download them, and get them running here or on a Modal cloud GPU (--modal)."""
from __future__ import annotations

import argparse
import platform
import sys
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from importlib import metadata, util
from pathlib import Path

from . import config as C
from . import engines, hub, runner
from .engines import airllm as air, colibri as coli, stage
from . import modal as cloud
from .config import Config, Model

GB = 1024**3


# ---------------------------------------------------------------- output helpers

def size(n: int | None) -> str:
    if not n:
        return "-"
    for unit, d in (("TB", 1024**4), ("GB", GB), ("MB", 1024**2), ("KB", 1024)):
        if n >= d:
            return f"{n / d:.1f} {unit}"
    return f"{n} B"


def table(rows: list[list], headers: list[str]) -> None:
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    w = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(w[i]) for i, h in enumerate(headers)).rstrip())
    print("  ".join("-" * x for x in w))
    for r in rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())


def gated(g) -> str:
    return "-" if not g else ("yes" if g is True else str(g))


def confirm(question: str, yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        raise SystemExit(f"{question} (not a terminal: rerun with --yes)")
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


# ---------------------------------------------------------------- commands

def cmd_doctor(cfg: Config, a) -> None:
    print(f"python          {platform.python_version()} on {platform.system()} {platform.machine()}")
    for p in ("huggingface_hub", "hf_xet", "torch", "transformers", "accelerate", "airllm", "mlx", "modal"):
        print(f"{p:<16}{version(p)}")
    print(f"config          {cfg.path} (mode {oct(cfg.path.stat().st_mode & 0o777)})")
    print(f"cache_dir       {cfg.cache_dir} ({'exists' if cfg.cache_dir.exists() else 'will be created'}), "
          f"{size(hub.free_bytes(cfg.cache_dir))} free (limit keeps {cfg.min_free_gb:g} GB)")
    print(f"RAM             {size(runner.system_ram())}")
    if util.find_spec("torch"):
        import torch

        dev = runner.pick_device(cfg.device)
        if dev == "cuda":
            gpus = [f"{torch.cuda.get_device_name(i)} {size(torch.cuda.get_device_properties(i).total_memory)}"
                    for i in range(torch.cuda.device_count())]
            print(f"device          cuda: {', '.join(gpus)}")
        else:
            print(f"device          {dev}")
        print(f"fits            weights up to ~{size(runner.memory_budget(dev))} (bigger: use --modal)")
    else:
        print("device          unknown: torch not installed (uv sync --extra run)")
    if cfg.token:
        try:
            print(f"hf token        ok, user {hub.whoami(cfg)}")
        except Exception as e:
            print(f"hf token        FAILED: {type(e).__name__}: {e}")
    else:
        print("hf token        none (set hf.token): gated models and likes need it")
    if not util.find_spec("modal"):
        print("modal           not installed (uv sync --extra modal)")
    else:
        try:
            print(f"modal           {cloud.check(cfg)}")
        except BaseException as e:
            print(f"modal           FAILED: {e}")


def cmd_likes(cfg: Config, a) -> None:
    lk = hub.liked(cfg, a.user)
    known = cfg.by_repo()
    infos = hub.remote_many(cfg, [known.get(r.lower(), Model(r, r)) for r in lk["models"]])
    print(f"{len(lk['models'])} liked models of {lk['user']}\n")
    table([[i.repo, i.task, size(i.size), gated(i.gated), i.license,
            known[i.repo.lower()].name if i.repo.lower() in known else "-"] + ([i.error] if i.error else [])
           for i in infos], ["repo", "task", "download", "gated", "license", "in config"])
    for kind in ("datasets", "spaces"):
        if lk[kind]:
            print(f"\nliked {kind}: " + ", ".join(lk[kind]))
    if a.add:
        new = [r for r in lk["models"] if r.lower() not in known]
        if not new:
            print("\nall liked models are already in config.yaml")
            return
        names = C.append_models(cfg.path, new, f"added by `fmm likes --add` on {date.today()}")
        print(f"\nadded to {cfg.path.name} (download: false): " + ", ".join(names))


def cmd_list(cfg: Config, a) -> None:
    models = list(cfg.models.values())
    infos = hub.remote_many(cfg, models) if not a.offline else [None] * len(models)
    have = hub.local(cfg)
    held = cloud.stored(cfg) if a.modal else None
    acc = []
    if a.check:
        with ThreadPoolExecutor(8) as ex:
            acc = list(ex.map(lambda m: hub.access(cfg, m.repo), models))
    rows = []
    for k, (m, i) in enumerate(zip(models, infos)):
        row = [m.name, m.repo, "*" if m.download else "", size(i.size) if i else "?", size(have.get(m.repo.lower()))]
        if held is not None:
            row.append(size(held.get(m.repo.lower())))
        if a.check:
            row.append(acc[k])
        rows.append(row + [m.role])
    heads = ["name", "repo", "all", "download", "local"] + (["modal"] if held is not None else []) + \
        (["access"] if a.check else []) + ["role"]
    table(rows, heads)
    print("\nall = part of `fmm download --all`; local = bytes in", cfg.cache_dir)


def cmd_info(cfg: Config, a) -> None:
    m = cfg.model(a.name)
    i = hub.remote(cfg, m)
    if i.error:
        raise SystemExit(f"{m.repo}: {i.error}")
    p = hub.local_path(cfg, m)
    print(f"name      {m.name}\nrepo      {m.repo}  https://huggingface.co/{m.repo}\nrole      {m.role or '-'}")
    print(f"task      {i.task or '-'}\nlicense   {i.license or '-'}\ngated     {gated(i.gated)}  "
          f"(access: {hub.access(cfg, m.repo)})")
    print(f"params    {f'{i.params / 1e9:.2f}B' if i.params else '-'}\ndownload  {size(i.size)} in {len(i.files)} files")
    print(f"local     {p or 'not downloaded'}")
    for f, s in sorted(i.files, key=lambda x: -x[1])[: a.files]:
        print(f"  {size(s):>9}  {f}")
    if len(i.files) > a.files:
        print(f"  ... {len(i.files) - a.files} more")


def selection(cfg: Config, a) -> list[Model]:
    """Named models, then --all, then --liked, without repeats."""
    models: list[Model] = [cfg.model(n) for n in a.names]
    if a.all:
        models += [m for m in cfg.models.values() if m.download]
    if a.liked:
        known = cfg.by_repo()
        models += [known.get(r.lower(), Model(r, r)) for r in hub.liked(cfg)["models"]]
    seen, uniq = set(), []
    for m in models:
        if m.repo.lower() not in seen:
            seen.add(m.repo.lower())
            uniq.append(m)
    return uniq


def cmd_download(cfg: Config, a) -> None:
    uniq = selection(cfg, a)
    if not uniq:
        raise SystemExit("nothing to download: name models, or use --all / --liked")
    infos = hub.remote_many(cfg, uniq)
    if a.modal:
        have, free, where = cloud.stored(cfg), None, cloud.where(cfg)
    else:
        have, free, where = hub.local(cfg), hub.free_bytes(cfg.cache_dir), str(cfg.cache_dir)
    plan, rows, total = [], [], 0
    for m, i in zip(uniq, infos):
        got = have.get(m.repo.lower(), 0)
        if i.error:
            status = f"skip: {i.error}"
        elif i.gated and (acc := hub.access(cfg, m.repo)) != "ok":
            status = f"skip: {acc}"
        elif not i.files:
            status = "skip: no files transformers can load (GGML etc.)"
        elif got and got >= 0.99 * i.size:
            status = "have"
        elif i.size > cfg.max_download_gb * GB and not a.force:
            status = f"skip: > {cfg.max_download_gb:g} GB (--force)"
        elif free is not None and free - total - i.size < cfg.min_free_gb * GB and not a.force:
            status = f"skip: would leave < {cfg.min_free_gb:g} GB free"
        else:
            status = "get" if not got else "resume"
            plan.append((m, i))
            total += i.size - got
        rows.append([m.name, m.repo, size(i.size), status])
    table(rows, ["name", "repo", "size", "plan"])
    print(f"\nto fetch: {len(plan)} models, about {size(total)} into {where}"
          + (f" ({size(free)} free)" if free is not None else ""))
    if not plan or a.dry_run or not confirm("download now?", a.yes):
        return
    for m, i in plan:
        print(f"\n== {m.name} ({m.repo}, {size(i.size)})", flush=True)
        try:
            print(cloud.download(cfg, m) if a.modal else hub.download(cfg, m))
        except Exception as e:
            print(f"FAILED {m.repo}: {type(e).__name__}: {e}")


@contextmanager
def airllm_root(cfg: Config, a, p: Path, need: int, use_stage: bool, keep: bool):
    """The folder AirLLM's split layers are read from for this run: its home on the big drive, or a staged
    copy on the internal disk. Checks the disk before a first split."""
    root = air.root(cfg)
    first = not air.split_done(root, p)
    if first:
        root.mkdir(parents=True, exist_ok=True)
        free = hub.free_bytes(root)
        if free - need < cfg.min_free_gb * GB and not a.force:
            raise SystemExit(f"airllm first splits the model into {root}: needs ~{size(need)}, "
                             f"{size(free)} free, limit keeps {cfg.min_free_gb:g} GB (--force, or set "
                             f"airllm.shards_dir)")
    if not use_stage:
        yield root
        return
    with stage.staged(root, air.shards_dir(Path(), p), stage.stage_root(cfg) / "airllm",
                      need if first else 0, int(cfg.min_free_gb * GB), keep) as fast:
        yield fast


def resolve_engine(cfg: Config, a, m: Model):
    """(snapshot path, engine choice, weight bytes) for a local run, or SystemExit."""
    if not (util.find_spec("torch") and util.find_spec("transformers")):
        raise SystemExit("torch/transformers not installed: uv sync --extra run")
    p = hub.local_path(cfg, m)
    if p is None:
        raise SystemExit(f"{m.repo} is not downloaded: fmm download {m.name}   (or run it remotely: --modal)")
    dev = runner.pick_device(cfg.device)
    need, budget = runner.weights_bytes(p), runner.memory_budget(dev)
    pref = a.engine or m.engine or cfg.engine
    if a.force and pref == "auto":
        pref = "transformers"  # --force: load it whole anyway, as before engines existed
    return p, engines.choose(cfg, p, pref, need, budget, dev), need


def cmd_hidden(cfg: Config, a) -> None:
    from . import hidden as H

    m = cfg.model(a.name)
    items = H.read_stimuli(Path(a.stimuli))
    p = hub.local_path(cfg, m)
    dest = H.out_dir(cfg, p, a.pool) if p else None
    if p is not None and H.n_layers(p):  # all cached: no engine, no staging, no model load
        want = H.parse_layers(a.layers, H.n_layers(p))
        if all(set(want) <= H._cached_layers(dest / f"{H.key(t)}.safetensors") for _, t in items):
            rows = H.extract(None, p, items, dest, a.layers, a.pool, a.batch_tokens)
            return write_hidden_manifest(H, rows, a, dest)
    p, ch, need = resolve_engine(cfg, a, m)
    if ch.engine not in ("transformers", "airllm"):
        raise SystemExit(f"{m.name}: hidden states need transformers or airllm "
                         f"({ch.why if ch.engine is None else 'colibri gives text and logprobs only'})")
    print(f"engine: {ch.why}", flush=True)
    use_stage = ch.engine == "airllm" and (a.stage if a.stage is not None else stage.enabled(cfg))
    keep = a.keep_staged if a.keep_staged is not None else stage.keep(cfg)
    dev = runner.pick_device(cfg.device)
    dt = runner.pick_dtype(cfg.dtype, dev)

    if ch.engine == "transformers":
        def load():
            model, _ = runner._load(p, dev, dt)
            return model, runner._tokenizer(p), next(model.parameters()).device
        rows = H.extract(load, p, items, dest, a.layers, a.pool, a.batch_tokens)
    else:
        with airllm_root(cfg, a, p, need, use_stage, keep) as root:
            def load():
                t0 = time.time()
                model = air.load(p, root, dev, dt)
                print(f"loaded via airllm on {dev} in {time.time() - t0:.1f}s", flush=True)
                return model, model.tokenizer, dev
            rows = H.extract(load, p, items, dest, a.layers, a.pool, a.batch_tokens)
    write_hidden_manifest(H, rows, a, dest)


def write_hidden_manifest(H, rows, a, dest: Path) -> None:
    f = Path(a.manifest) if a.manifest else dest / f"manifest-{Path(a.stimuli).stem}.tsv"
    H.write_manifest(rows, f)
    print(f"manifest: {f}")


def cmd_run(cfg: Config, a) -> None:
    m = cfg.model(a.name)
    if a.modal:
        print(cloud.run(cfg, m, a.gpu, a.prompt, a.hidden, a.max_new_tokens))
        return
    p, ch, need = resolve_engine(cfg, a, m)
    if ch.engine is None and runner.model_type(p) is None:
        print(runner.smoke(p))  # not a transformers checkpoint: the report says where its files are
        return
    if ch.engine is None:
        raise SystemExit(f"{m.name}: no engine can run it here ({ch.why}).\n"
                         f"Run it on a cloud GPU: fmm run {m.name} --modal")
    print(f"engine: {ch.why}", flush=True)
    use_stage = a.stage if a.stage is not None else stage.enabled(cfg)
    keep = a.keep_staged if a.keep_staged is not None else stage.keep(cfg)
    if use_stage and ch.engine == "transformers":
        print("stage: skipped (transformers reads the weights once into memory)")
    if ch.engine == "airllm":
        with airllm_root(cfg, a, p, need, use_stage, keep) as root:
            print(air.smoke(p, root, cfg.device, cfg.dtype, a.prompt, a.hidden, a.max_new_tokens), flush=True)
    elif ch.engine == "colibri":
        if use_stage:
            home = coli.settings(cfg)["models_dir"]
            if coli.PREPARE.get(runner.model_type(p)) == "link":
                coli.prepare(cfg, p)  # links at home, so staging copies the real weights to the fast disk
            first = not coli.prepared_dir(cfg, p).exists()
            with stage.staged(home, coli.prepared_rel(p), stage.stage_root(cfg) / "colibri",
                              need if first else 0, int(cfg.min_free_gb * GB), keep) as fast:
                print(coli.smoke(cfg, p, a.prompt, a.hidden, a.max_new_tokens, models_dir=fast), flush=True)
        else:
            print(coli.smoke(cfg, p, a.prompt, a.hidden, a.max_new_tokens))
    else:
        print(runner.smoke(p, cfg.device, cfg.dtype, a.prompt, a.hidden, a.max_new_tokens))


def cmd_engines(cfg: Config, a) -> None:
    print(f"transformers  {version('transformers')}: whole model in memory")
    print(f"airllm        {version('airllm')}: one layer at a time from disk; split layers go to {air.root(cfg)}")
    home = coli.settings(cfg)["home"]
    print(f"colibri       {'ready at ' + str(home) if coli.coli(cfg) else 'not set up'}: big MoE models, "
          f"text + logprobs; prepared models go to {coli.settings(cfg)['models_dir']}")
    if not coli.coli(cfg):
        print("\n" + coli.INSTALL)
    if not util.find_spec("torch"):
        raise SystemExit("\ntorch not installed: uv sync --extra run")
    dev = runner.pick_device(cfg.device)
    budget = runner.memory_budget(dev)
    known = cfg.by_repo()
    models = list(cfg.models.values()) + [Model(r, r) for r in hub.local(cfg) if r not in known]
    rows, notes = [], []
    for m in models:
        p = hub.local_path(cfg, m)
        if p is None:
            continue
        need = runner.weights_bytes(p)
        ok = [engines.can_run(e, cfg, p) for e in engines.ORDER]
        ch = engines.choose(cfg, p, m.engine or cfg.engine, need, budget, dev)
        rows.append([m.name, size(need), *("yes" if o else "-" for o, _ in ok), ch.engine or "none"])
        if ch.engine is None:
            notes.append(f"{m.name}: {ch.why}")
    print(f"\ndownloaded models on {dev} (~{size(budget)} fits in memory):\n")
    table(rows, ["name", "weights", *engines.ORDER, "fmm run uses"])
    for n in notes:
        print(n)

def stage_homes(cfg: Config) -> dict[str, Path]:
    """engine -> the big-drive folder its staged copies belong to."""
    return {"airllm": air.root(cfg), "colibri": coli.settings(cfg)["models_dir"]}


def cmd_unstage(cfg: Config, a) -> None:
    root = stage.stage_root(cfg)
    want = None if a.all or not a.name else "models--" + cfg.model(a.name).repo.replace("/", "--")
    found = [(eng, rel, n) for eng in stage_homes(cfg) for rel, n in stage.copies(root / eng)]
    if not a.name and not a.all:
        if not found:
            print(f"nothing staged in {root}")
            return
        table([[eng, str(rel), size(n)] for eng, rel, n in found], ["engine", "staged copy", "size"])
        print(f"\n{size(sum(n for *_, n in found))} in {root}. Free it: fmm unstage NAME, or fmm unstage --all")
        return
    picked = [(eng, rel) for eng, rel, _ in found if want is None or rel.parts[0].lower() == want.lower()]
    if not picked:
        print(f"nothing staged for {a.name}" if a.name else f"nothing staged in {root}")
        return
    freed = sum(stage.release(stage_homes(cfg)[eng], rel, root / eng) for eng, rel in picked)
    print(f"freed {size(freed)} on the internal disk")


def cmd_path(cfg: Config, a) -> None:
    p = hub.local_path(cfg, cfg.model(a.name))
    if p is None:
        raise SystemExit(f"{a.name} is not downloaded")
    print(p)


def cmd_remove(cfg: Config, a) -> None:
    m = cfg.model(a.name)
    got = hub.local(cfg).get(m.repo.lower())
    if not got:
        raise SystemExit(f"{m.repo} is not in {cfg.cache_dir}")
    if confirm(f"delete {m.repo} ({size(got)}) from {cfg.cache_dir}?", a.yes):
        print(f"freed {size(hub.remove(cfg, m))}")


# ---------------------------------------------------------------- entry point

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fmm", description=__doc__)
    p.add_argument("--config", help="config file (default: fMRIModels/config.yaml or $FMM_CONFIG)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check this machine: packages, device, disk, tokens, Modal")

    s = sub.add_parser("likes", help="list liked (hearted) models on Hugging Face")
    s.add_argument("--user", help="whose likes (default: hf.user or the token's owner)")
    s.add_argument("--add", action="store_true", help="append liked models missing from config.yaml")

    s = sub.add_parser("list", help="list configured models with remote and local sizes")
    s.add_argument("--check", action="store_true", help="also check gated access")
    s.add_argument("--modal", action="store_true", help="also show what the Modal volume holds")
    s.add_argument("--offline", action="store_true", help="skip remote sizes")

    s = sub.add_parser("info", help="details of one model")
    s.add_argument("name")
    s.add_argument("--files", type=int, default=15, help="how many files to show")

    s = sub.add_parser("download", help="download models (named, --all, or --liked)")
    s.add_argument("names", nargs="*")
    s.add_argument("--all", action="store_true", help="every model with download: true")
    s.add_argument("--liked", action="store_true", help="every liked model (size limits apply)")
    s.add_argument("--modal", action="store_true", help="into the Modal volume instead of this machine")
    s.add_argument("--dry-run", action="store_true", help="show the plan only")
    s.add_argument("--force", action="store_true", help="ignore size and free-space limits")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask")

    s = sub.add_parser("run", help="load a model and run it once (smoke test)")
    s.add_argument("name")
    s.add_argument("--prompt", default="In my head I said")
    s.add_argument("--hidden", action="store_true", help="print hidden-state shapes instead of generating")
    s.add_argument("--max-new-tokens", type=int, default=30)
    s.add_argument("--modal", action="store_true", help="run on a Modal cloud GPU")
    s.add_argument("--gpu", help="Modal GPU type (default: modal.gpu in config)")
    s.add_argument("--engine", choices=C.ENGINES, help="transformers, airllm or colibri (default: engine in "
                   "config; auto = transformers if it fits in memory, else airllm, else colibri)")
    s.add_argument("--force", action="store_true", help="skip the memory and disk checks (auto: use transformers)")
    s.add_argument("--stage", action=argparse.BooleanOptionalAction, default=None,
                   help="airllm/colibri: copy the engine's files to the internal disk (stage.dir) for the run, "
                        "then back to the big drive (default: stage.enabled in config.yaml)")
    s.add_argument("--keep-staged", action=argparse.BooleanOptionalAction, default=None,
                   help="leave the staged copy in stage.dir after the run, so the next run skips the copy "
                        "(default: stage.keep in config.yaml; free it with fmm unstage)")

    sub.add_parser("engines", help="which engine can run each downloaded model here (transformers/airllm/colibri)")

    s = sub.add_parser("hidden", help="hidden states for a file of stimuli, batched and cached on disk")
    s.add_argument("name")
    s.add_argument("stimuli", help="one stimulus per line, or a .tsv/.csv with a `text` column (and `id`)")
    s.add_argument("--layers", default="all", help="hidden_states to keep: all, or e.g. 0,20-40,-1 "
                                                   "(0 = embeddings, -1 = last layer); default all")
    s.add_argument("--pool", choices=["tokens", "mean", "last"], default="tokens",
                   help="per stimulus: every token (default), the mean over non-special tokens, or the last token")
    s.add_argument("--batch-tokens", type=int, default=4096,
                   help="padded tokens per forward pass (default 4096); bigger = fewer passes, more memory")
    s.add_argument("--manifest", help="where to write the id -> file table (default: beside the files)")
    s.add_argument("--engine", choices=["auto", "transformers", "airllm"])
    s.add_argument("--force", action="store_true", help="as for fmm run")
    s.add_argument("--stage", action=argparse.BooleanOptionalAction, default=None,
                   help="airllm: read split layers from a copy on the internal disk (default: stage.enabled)")
    s.add_argument("--keep-staged", action=argparse.BooleanOptionalAction, default=None,
                   help="leave that copy there after the run (default: stage.keep)")

    s = sub.add_parser("unstage", help="list staged copies on the internal disk, or copy one back and free it")
    s.add_argument("name", nargs="?", help="model whose staged copies to free")
    s.add_argument("--all", action="store_true", help="free every staged copy")

    s = sub.add_parser("path", help="print a downloaded model's local folder")
    s.add_argument("name")

    s = sub.add_parser("remove", help="delete a model from the local cache")
    s.add_argument("name")
    s.add_argument("-y", "--yes", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    cfg = C.load(a.config)
    C.apply_env(cfg)
    try:
        globals()[f"cmd_{a.cmd}"](cfg, a)
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
