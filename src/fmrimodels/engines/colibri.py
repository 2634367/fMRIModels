"""colibri engine (github.com/JustVugg/colibri): C engines for big mixture-of-experts models that keep the hot
experts in RAM and stream the rest from disk, driven through colibri's own OpenAI-style server.

fmm never clones or builds colibri. Point `colibri.home` in config.yaml at a checkout built once by hand:
    brew install libomp            # macOS; Linux: build-essential
    git clone https://github.com/JustVugg/colibri <home>
    make -C <home>/c qwen36        # the engine for Qwen3 / Qwen3.5 / Qwen3.6 checkpoints
    make -C <home>/c qwen38        # the engine for Qwen3.8-Flash-Next (model_type qwen4_exp)

A run: prepare the model once (convert a Qwen3 snapshot with colibri's converter, or link a DeepSeek V4
snapshot or a Qwen3.8-Flash-Next one, which colibri reads as they are) into `colibri.models_dir`, start `coli serve` on `colibri.port`, wait
for /health, send one /v1/completions, stop the server. Text and prompt logprobs only: colibri does not
expose hidden states over its API.

colibri picks its engine from config.json `model_type` (its c/family_registry.py). It has no Llama, Qwen2 or
GPT engine, so those run on transformers or airllm instead. Only the standard library is used here.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .. import runner

# model_type -> how fmm prepares it. "convert": c/tools/convert_qwen36.py; "link": colibri reads the HF
# safetensors as they are (fmm links them into its own folder, since colibri writes state files next to them).
PREPARE = {
    "qwen3": "convert", "qwen3_moe": "convert",
    "qwen3_5": "convert", "qwen3_5_text": "convert", "qwen3_5_moe": "convert", "qwen3_5_moe_text": "convert",
    "deepseek_v4": "link",
    "qwen4_exp": "link", "qwen4_exp_text": "link",  # Qwen3.8-Flash-Next: colibri reads the FP8 shards as they are
}
# Families colibri runs that fmm does not prepare yet (each needs its own colibri converter or GGUF import).
OTHER = {"glm_moe_dsa", "glm5_moe", "glm", "mistral_large4", "glm5_next", "glm5_next_text", "inkling",
         "inkling2", "inkling2_text", "kimi_k3", "kimi_linear", "kimi_k31", "olmoe",
         "deepseek_v41", "deepseek_v41_text", "mimo_v2", "flint", "muse_spark", "lfm3", "lfm3_vl"}
# model_type -> (C engine binary in <home>/c, its make target), from colibri's c/family_registry.py.
ENGINE_BINARY = {**{t: ("qwen36", "qwen36") for t, how in PREPARE.items() if how == "convert"},
                 "qwen4_exp": ("qwen38", "qwen38"), "qwen4_exp_text": ("qwen38", "qwen38")}

INSTALL = ("colibri is not set up: build it once, then set colibri.home in config.yaml\n"
           "  brew install libomp\n"
           "  git clone https://github.com/JustVugg/colibri ~/colibri\n"
           "  make -C ~/colibri/c qwen36")


def settings(cfg) -> dict:
    s = cfg.section("colibri")
    home = Path(os.path.expanduser(str(s["home"]))) if s.get("home") else None
    models = (Path(os.path.expanduser(str(s["models_dir"]))) if s.get("models_dir")
              else cfg.cache_dir.resolve().parent / "colibri")  # beside the HF cache, on the same disk
    return {"home": home, "models_dir": models, "port": int(s.get("port") or 8011),
            "ready_timeout_s": int(s.get("ready_timeout_s") or 1800),
            "serve_args": [str(x) for x in (s.get("serve_args") or [])]}  # extra `coli serve` flags


def coli(cfg) -> Path | None:
    home = settings(cfg)["home"]
    p = home / "c" / "coli" if home else None
    return p if p and p.exists() else None


def supported(cfg, path: Path) -> tuple[bool, str]:
    mt = runner.model_type(path)
    if mt in OTHER:
        return False, f"colibri runs {mt}, but fmm does not prepare it yet (see colibri's docs for its converter)"
    if mt not in PREPARE:
        return False, f"colibri has no engine for model_type {mt!r}"
    if coli(cfg) is None:
        return False, "colibri not set up (colibri.home in config.yaml; `fmm engines` shows how)"
    binary, target = ENGINE_BINARY.get(mt, (None, None))
    if binary and not (settings(cfg)["home"] / "c" / binary).exists():
        return False, f"colibri's {binary} engine is not built: make -C {settings(cfg)['home'] / 'c'} {target}"
    return True, ""


def prepared_rel(path: Path) -> Path:
    """<models--org--repo>/<revision>: the prepared folder under models_dir."""
    return Path(path.parent.parent.name) / path.name


def prepared_dir(cfg, path: Path, models_dir: Path | None = None) -> Path:
    return (models_dir or settings(cfg)["models_dir"]) / prepared_rel(path)


def prepare(cfg, path: Path, models_dir: Path | None = None) -> tuple[Path, str]:
    """The folder to serve, made once. Returns it and a note on what was done."""
    out = prepared_dir(cfg, path, models_dir)
    how = PREPARE[runner.model_type(path)]
    if how == "link":
        if not (out / "config.json").exists():
            out.mkdir(parents=True, exist_ok=True)
            for f in path.iterdir():
                (out / f.name).symlink_to(f.resolve())
            return out, f"linked snapshot files into {out}"
        return out, ""
    if (out / "qwen36_meta.json").exists():
        return out, ""
    out.parent.mkdir(parents=True, exist_ok=True)
    tool = settings(cfg)["home"] / "c" / "tools" / "convert_qwen36.py"
    t0 = time.time()
    r = subprocess.run([sys.executable, str(tool), "--model", str(path), "--out", str(out)], cwd=tool.parent)
    if r.returncode != 0:
        raise RuntimeError(f"colibri's converter failed (exit {r.returncode}): {tool}")
    return out, f"converted with colibri's convert_qwen36.py into {out} in {time.time() - t0:.0f}s"


def _get(url: str, timeout: float = 5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_ready(base: str, proc: subprocess.Popen, timeout_s: int) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"coli serve exited with code {proc.returncode} before it was ready")
        try:
            if _get(f"{base}/health")[0] == 200:
                return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError(f"coli serve not ready after {timeout_s}s")


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)  # colibri drains and exits within ~30 s
    try:
        proc.wait(45)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def smoke(cfg, path: str | Path, prompt: str = "In my head I said", hidden: bool = False,
          max_new_tokens: int = 30, models_dir: Path | None = None) -> str:
    """Run the snapshot at `path` once through colibri. Returns a report (text). `models_dir` overrides
    colibri.models_dir (staging)."""
    path = Path(path)
    s = settings(cfg)
    out = []
    t0 = time.time()
    model_dir, note = prepare(cfg, path, models_dir)
    if note:
        out.append(note)
    base = f"http://127.0.0.1:{s['port']}"
    log = prepared_dir(cfg, path).parent / f"{path.name}.serve.log"  # beside the home copy, even when staged
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, COLI_METAL=os.environ.get("COLI_METAL", "0"))  # logprobs need the CPU path
    with open(log, "w") as fh:
        proc = subprocess.Popen([sys.executable, str(coli(cfg)), "serve", "--model", str(model_dir),
                                 "--host", "127.0.0.1", "--port", str(s["port"]), *s["serve_args"]],
                                stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=coli(cfg).parent)
        try:
            _wait_ready(base, proc, s["ready_timeout_s"])
            ids = [m.get("id") for m in _get(f"{base}/v1/models")[1].get("data", [])]
            out.append(f"loaded {runner.model_type(path)} via colibri ({ids[0] if ids else '?'}) "
                       f"in {time.time() - t0:.1f}s (server log: {log})")
            if hidden:
                out.append("hidden states: not available with colibri (its API gives text and logprobs only)")
            body = {"model": ids[0] if ids else "", "prompt": prompt, "max_tokens": max_new_tokens,
                    "temperature": 0}
            t0 = time.time()
            try:
                res = _post(f"{base}/v1/completions", {**body, "logprobs": 1, "echo": True}, 3600)
            except urllib.error.HTTPError:  # an engine without logprobs: plain completion
                res = _post(f"{base}/v1/completions", body, 3600)
            dt_s = time.time() - t0
            ch = (res.get("choices") or [{}])[0]
            text = ch.get("text", "")
            lp = ch.get("logprobs") or {}
            if lp:
                text = text[len(prompt):] if text.startswith(prompt) else text
            n = (res.get("usage") or {}).get("completion_tokens") or 0
            out.append(f"prompt: {prompt!r}")
            out.append(f"output: {text!r}")
            out.append(f"{n} tokens in {dt_s:.1f}s ({n / max(dt_s, 1e-9):.2f} tok/s)")
            pairs = list(zip(lp.get("tokens") or [], lp.get("token_logprobs") or []))[:8]
            if pairs:
                out.append("logprobs: " + "  ".join(f"{t!r}:{v:.2f}" if v is not None else f"{t!r}:-"
                                                    for t, v in pairs))
        finally:
            _stop(proc)
    return "\n".join(out)
