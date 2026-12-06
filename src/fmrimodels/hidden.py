"""Hidden states for a list of stimuli, batched and cached on disk.

A streaming engine (AirLLM) reads every layer from disk once per forward pass, whatever the batch holds, so
stimuli go through in batches of up to `batch_tokens` padded tokens (shortest first, to waste little padding).
Padding is on the right: with causal attention the real tokens never see the pads, so a batched stimulus gets
the same hidden states as one run alone (up to float rounding).

Each stimulus is saved once, as <hidden.dir>/<models--org--repo>/<revision>/<pool>/<key>.safetensors, where
key is a hash of the text. Tensors are named layer.000 (embeddings) to layer.NNN (output of layer NNN; for
Llama-style models transformers applies the final norm to the last one). With pool "tokens" each is
(n_tokens, hidden); with "mean" (over non-special tokens) or "last" each is (hidden,). The file's metadata
holds the text, the token ids and the token strings. A later run with the same text, model and pool reads the
file instead of computing; asking for layers a file lacks computes them and adds them to it.

Importing this module does not import torch.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

POOLS = ("tokens", "mean", "last")


def root(cfg) -> Path:
    """hidden.dir in config.yaml, default a `hidden` folder beside the HF cache (on the same disk)."""
    d = cfg.section("hidden").get("dir")
    return Path(os.path.expanduser(str(d))) if d else cfg.cache_dir.resolve().parent / "hidden"


def out_dir(cfg, path: Path, pool: str) -> Path:
    return root(cfg) / path.parent.parent.name / path.name / pool


def key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:20]


def read_stimuli(f: Path) -> list[tuple[str, str]]:
    """(id, text) pairs. A .tsv/.csv needs a `text` column (an `id` column is optional); any other file is one
    stimulus per line, blank lines skipped, ids = line numbers."""
    f = Path(f)
    if f.suffix.lower() in (".tsv", ".csv"):
        with open(f, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t" if f.suffix.lower() == ".tsv" else ","))
        if not rows or "text" not in rows[0]:
            raise SystemExit(f"{f}: needs a header row with a `text` column")
        items = [(str(r.get("id") or i), r["text"]) for i, r in enumerate(rows, 1) if (r["text"] or "").strip()]
    else:
        lines = f.read_text(encoding="utf-8").splitlines()
        items = [(str(i), t) for i, t in enumerate(lines, 1) if t.strip()]
    ids = [i for i, _ in items]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{f}: ids are not unique")
    return items


def n_layers(path: Path) -> int | None:
    """Decoder layers from config.json (num_hidden_layers, or text_config's), if given."""
    c = json.loads((path / "config.json").read_text())
    n = c.get("num_hidden_layers") or (c.get("text_config") or {}).get("num_hidden_layers")
    return int(n) if n else None


def parse_layers(spec: str | None, n: int) -> list[int]:
    """'all' / None, or a comma list of indices and ranges ('0,8-12,-1'), over hidden_states 0..n
    (0 = embeddings, n = last layer). Negative indices count from the end."""
    if not spec or spec == "all":
        return list(range(n + 1))
    out = set()
    for part in (x.strip() for x in spec.split(",")):
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        if m:
            out.update(range(int(m[1]), int(m[2]) + 1))
        elif re.fullmatch(r"-?\d+", part):
            i = int(part)
            out.add(i + n + 1 if i < 0 else i)
        else:
            raise SystemExit(f"layers: cannot read {part!r} (use e.g. all, 0,8-12,-1)")
    bad = [i for i in out if not 0 <= i <= n]
    if bad:
        raise SystemExit(f"layers {sorted(bad)} out of range 0..{n}")
    return sorted(out)


def name(layer: int) -> str:
    return f"layer.{layer:03d}"


def _cached_layers(f: Path) -> set[int]:
    if not f.exists():
        return set()
    from safetensors import safe_open

    with safe_open(str(f), "pt") as fh:
        return {int(k.split(".")[1]) for k in fh.keys() if k.startswith("layer.")}


def batches(lengths: list[int], batch_tokens: int) -> list[list[int]]:
    """Indices grouped shortest first, each group's (size x longest) at most batch_tokens (at least one)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > batch_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def extract(load, path: Path, items: list[tuple[str, str]], dest: Path, layers: str | None = None,
            pool: str = "tokens", batch_tokens: int = 4096, log=print) -> list[dict]:
    """Hidden states for (id, text) items into `dest`, computing only what is not cached.

    load: a function returning (model, tokenizer, device), called only if something must be computed.
    Returns one manifest row per item: id, file, status (cached/computed), text."""
    if pool not in POOLS:
        raise SystemExit(f"pool {pool!r} is not one of {', '.join(POOLS)}")
    dest.mkdir(parents=True, exist_ok=True)
    n = n_layers(path)
    want = parse_layers(layers, n) if n else None
    files = {t: dest / f"{key(t)}.safetensors" for _, t in items}
    todo = sorted({t for _, t in items if want is None or not set(want) <= _cached_layers(files[t])})
    log(f"{len(items)} stimuli: {len(items) - sum(1 for _, t in items if t in todo)} cached, "
        f"{len(todo)} to compute -> {dest}")
    status = {t: "cached" for _, t in items}
    if todo:
        import torch
        from safetensors.torch import load_file, save_file

        model, tok, device = load()
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        enc = [tok(t)["input_ids"] for t in todo]
        special = set(tok.all_special_ids)
        groups = batches([len(e) for e in enc], batch_tokens)
        t_all = time.time()
        for g_i, g in enumerate(groups, 1):
            t0 = time.time()
            width = max(len(enc[i]) for i in g)
            ids = torch.full((len(g), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(g), width), dtype=torch.long)
            for r, i in enumerate(g):
                ids[r, :len(enc[i])] = torch.tensor(enc[i])
                mask[r, :len(enc[i])] = 1
            with torch.no_grad():
                res = model(input_ids=ids.to(device), attention_mask=mask.to(device), output_hidden_states=True,
                            use_cache=False)
            hs = res.hidden_states
            if want is None:
                want = parse_layers(layers, len(hs) - 1)
            for r, i in enumerate(g):
                text, e = todo[i], enc[i]
                k = len(e)
                tensors = {}
                for layer in want:
                    x = hs[layer][r, :k].detach().to("cpu")
                    x = x.float() if x.dtype == torch.bfloat16 else x
                    if pool == "mean":
                        keep = torch.tensor([t not in special for t in e])
                        x = (x[keep] if keep.any() else x).float().mean(0).to(x.dtype)
                    elif pool == "last":
                        x = x[-1]
                    tensors[name(layer)] = x.contiguous()
                f = files[text]
                if f.exists():  # add the new layers to the ones already cached
                    tensors = {**load_file(str(f)), **tensors}
                meta = {"text": text, "repo_dir": path.parent.parent.name, "revision": path.name, "pool": pool,
                        "input_ids": json.dumps(e), "tokens": json.dumps(tok.convert_ids_to_tokens(e))}
                tmp = f.with_suffix(".tmp")
                save_file(tensors, str(tmp), metadata=meta)
                tmp.replace(f)
                status[text] = "computed"
            del res, hs
            log(f"batch {g_i}/{len(groups)}: {len(g)} stimuli x {width} tokens in {time.time() - t0:.1f}s")
        log(f"computed {len(todo)} stimuli in {time.time() - t_all:.1f}s")
    rows = []
    for i, t in items:
        rows.append({"id": i, "file": str(files[t]), "status": status[t], "text": t})
    return rows


def write_manifest(rows: list[dict], f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "file", "status", "text"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
