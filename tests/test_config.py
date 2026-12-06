import os
import shutil

import pytest

from fmrimodels import config as C
from fmrimodels import hub


def write(tmp_path, text, mode=0o600):
    p = tmp_path / "config.yaml"
    p.write_text(text)
    os.chmod(p, mode)
    return p


BASE = """
hf:
  token: ""
cache_dir: ~/somewhere
models:
  gpt1:
    repo: openai-community/openai-gpt
    role: primary
    download: true
  tiny: org/tiny
"""


def test_load_example_config():
    cfg = C.load(C.EXAMPLE_CONFIG)
    assert {"gpt1", "llama3b", "crisperwhisper"} <= set(cfg.models)
    assert cfg.section("modal")["volume"] == "fmm-models"


def test_load_and_resolve(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    cfg = C.load(write(tmp_path, BASE))
    assert cfg.token is None
    assert cfg.cache_dir == C.Path(os.path.expanduser("~/somewhere"))
    assert cfg.model("gpt1").download is True
    assert cfg.model("tiny").repo == "org/tiny"
    assert cfg.model("OpenAI-Community/openai-gpt").name == "gpt1"
    assert cfg.model("other/repo").name == "other/repo"
    with pytest.raises(SystemExit):
        cfg.model("nope")


def test_token_requires_private_file(tmp_path):
    with pytest.raises(SystemExit, match="chmod 600"):
        C.load(write(tmp_path, BASE.replace('token: ""', 'token: "hf_x"'), mode=0o644))
    assert C.load(write(tmp_path, BASE.replace('token: ""', 'token: "hf_x"'))).token == "hf_x"


def test_any_secret_requires_private_file(tmp_path):
    text = BASE + "modal:\n  token_secret: s\n"
    with pytest.raises(SystemExit, match="chmod 600"):
        C.load(write(tmp_path, text, mode=0o644))
    C.load(write(tmp_path, BASE, mode=0o644))  # no secrets: any mode is fine


def test_env_token_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert C.load(write(tmp_path, BASE)).token == "hf_env"


def test_patterns_bin_fallback_and_ignore():
    cfg = C.load(C.EXAMPLE_CONFIG)
    m = C.Model("x", "org/x")
    files = ["config.json", "model.safetensors", "original/consolidated.00.pth", "pytorch_model.bin", "onnx/m.onnx"]
    allow, ignore = hub.patterns(cfg, m, files)
    assert hub.selected(files, allow, ignore) == ["config.json", "model.safetensors"]
    old = ["config.json", "model.bin", "vocabulary.json"]
    allow, ignore = hub.patterns(cfg, m, old)
    assert hub.selected(old, allow, ignore) == old
    ggml = ["config.json", "m.ggmlv3.q4_0.bin", "ckpt.pth"]
    allow, ignore = hub.patterns(cfg, m, ggml)
    assert hub.selected(ggml, allow, ignore) == ["config.json", "ckpt.pth"]
    every = C.Model("k", "org/k", allow_patterns=["*"])
    allow, ignore = hub.patterns(cfg, every, files)
    assert hub.selected(files, allow, ignore) == files


def test_short_name():
    assert C.short_name("Qwen/Qwen4-35B-A3B", set()) == "qwen4-35b-a3b"
    assert C.short_name("a/Kimi_K3", {"kimi-k3"}) == "kimi-k3-2"


def test_append_models_keeps_comments(tmp_path):
    p = write(tmp_path, "# keep me\n" + BASE)
    names = C.append_models(p, ["org/New-Model", "org2/tiny"], "added in test")
    assert names == ["new-model", "tiny-2"]
    text = p.read_text()
    assert text.startswith("# keep me") and "# added in test" in text
    cfg = C.load(p)
    assert cfg.models["new-model"].repo == "org/New-Model" and not cfg.models["new-model"].download


def test_append_models_reverts_when_models_not_last(tmp_path):
    p = write(tmp_path, BASE + "device: cpu\n")
    before = p.read_text()
    with pytest.raises(SystemExit, match="last section"):
        C.append_models(p, ["org/new"], "x")
    assert p.read_text() == before
