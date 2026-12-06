import json
import os
import sys

import pytest

from fmrimodels import cli, engines
from fmrimodels import config as C
from fmrimodels.engines import airllm, colibri

GB = 1024**3
LLAMA = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.norm.weight", "lm_head.weight"]
GPT1 = ["transformer.tokens_embed.weight", "transformer.h.0.attn.c_attn.weight"]


def snapshot(tmp_path, model_type, weights, name="models--org--m"):
    p = tmp_path / name / "snapshots" / "abc"
    p.mkdir(parents=True)
    cfg = {"model_type": model_type} if model_type else {}
    (p / "config.json").write_text(json.dumps(cfg))
    (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {w: "x" for w in weights}}))
    return p


def config(tmp_path, extra=""):
    p = tmp_path / "config.yaml"
    p.write_text(f"cache_dir: {tmp_path}/hub\n{extra}models:\n  a:\n    repo: org/a\n    engine: airllm\n  b: org/b\n")
    os.chmod(p, 0o600)
    return C.load(p)


def test_engine_config(tmp_path):
    cfg = config(tmp_path, "engine: transformers\n")
    assert cfg.engine == "transformers"
    assert cfg.model("a").engine == "airllm" and cfg.model("b").engine is None
    assert config(tmp_path).engine == "auto"
    with pytest.raises(SystemExit, match="not one of"):
        config(tmp_path, "engine: vllm\n")


def test_airllm_layout_from_index_and_header(tmp_path):
    assert airllm.supported(snapshot(tmp_path, "llama", LLAMA))[0] is airllm.installed()
    ok, why = airllm.supported(snapshot(tmp_path, "openai-gpt", GPT1, "models--g"))
    assert not ok and "layout" in why
    # single-file checkpoint: names come from the safetensors header
    p = snapshot(tmp_path, "qwen2", [], "models--q")
    (p / "model.safetensors.index.json").unlink()
    header = json.dumps({w: {} for w in LLAMA[:3]} | {"__metadata__": {}}).encode()
    (p / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    assert airllm.weight_names(p) == LLAMA[:3]


def test_choose(tmp_path, monkeypatch):
    monkeypatch.setattr(airllm, "installed", lambda: True)
    cfg = config(tmp_path)
    llama = snapshot(tmp_path, "llama", LLAMA)
    gpt = snapshot(tmp_path, "openai-gpt", GPT1, "models--g")
    assert engines.choose(cfg, llama, "auto", 5 * GB, 20 * GB, "mps").engine == "transformers"
    assert engines.choose(cfg, llama, "auto", 50 * GB, 20 * GB, "mps").engine == "airllm"
    big_gpt = engines.choose(cfg, gpt, "auto", 50 * GB, 20 * GB, "mps")
    assert big_gpt.engine is None and "transformers: weights" in big_gpt.why
    assert engines.choose(cfg, gpt, "airllm", 1, 20 * GB, "mps").engine is None
    assert engines.choose(cfg, llama, "airllm", 1, 20 * GB, "mps").engine == "airllm"
    none = engines.choose(cfg, snapshot(tmp_path, None, LLAMA, "models--w"), "auto", 1, GB, "mps")
    assert none.engine is None and "its own package" in none.why


def test_colibri_support(tmp_path):
    cfg = config(tmp_path)
    q = snapshot(tmp_path, "qwen3", LLAMA)
    assert colibri.supported(cfg, q) == (False, "colibri not set up (colibri.home in config.yaml; `fmm engines` "
                                                "shows how)")
    assert "no engine" in colibri.supported(cfg, snapshot(tmp_path, "llama", LLAMA, "models--l"))[1]
    assert "does not prepare" in colibri.supported(cfg, snapshot(tmp_path, "olmoe", [], "models--o"))[1]
    home = tmp_path / "colibri"
    (home / "c").mkdir(parents=True)
    (home / "c" / "coli").write_text("")
    cfg = config(tmp_path, f"colibri:\n  home: {home}\n")
    assert "not built" in colibri.supported(cfg, q)[1]
    (home / "c" / "qwen36").write_text("")
    assert colibri.supported(cfg, q) == (True, "")
    assert colibri.prepared_dir(cfg, q) == tmp_path.resolve() / "colibri" / "models--org--m" / "abc"
    q38 = snapshot(tmp_path, "qwen4_exp", [], "models--q38")
    assert "make -C" in colibri.supported(cfg, q38)[1] and "qwen38" in colibri.supported(cfg, q38)[1]
    (home / "c" / "qwen38").write_text("")
    assert colibri.supported(cfg, q38) == (True, "")
    assert colibri.PREPARE["qwen4_exp"] == "link"


def test_import_does_not_import_engine_packages(monkeypatch):
    for mod in ("airllm", "mlx", "fmrimodels.cli", "fmrimodels.engines", "fmrimodels.engines.airllm"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    import fmrimodels.cli  # noqa: F401

    assert "airllm" not in sys.modules and "mlx" not in sys.modules


def test_engine_commands_parse():
    p = cli.parser()
    assert p.parse_args(["run", "llama3b", "--engine", "airllm"]).engine == "airllm"
    assert p.parse_args(["engines"]).cmd == "engines"


def test_staged_round_trip(tmp_path):
    from fmrimodels.engines import stage

    home_root, fast_root = tmp_path / "big", tmp_path / "fast"
    rel = __import__("pathlib").Path("models--org--m") / "abc"
    (home_root / rel).mkdir(parents=True)
    (home_root / rel / "layer0.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "blob").write_bytes(b"y" * 5)
    (home_root / rel / "linked.safetensors").symlink_to(tmp_path / "blob")
    logs = []
    with stage.staged(home_root, rel, fast_root, 0, 0, log=logs.append) as fast:
        assert fast == fast_root
        assert (fast / rel / "layer0.safetensors").read_bytes() == b"x" * 10
        assert not (fast / rel / "linked.safetensors").is_symlink()  # staged as a real copy
        (fast / rel / "state.json").write_text("{}")  # written by the engine during the run
    assert (home_root / rel / "state.json").read_text() == "{}"  # copied back
    assert (home_root / rel / "linked.safetensors").is_symlink()  # the link is left alone
    assert not fast_root.joinpath("models--org--m").exists()  # staged copy removed
    with pytest.raises(SystemExit, match="staging needs"):
        with stage.staged(home_root, rel, fast_root, 0, 10**18, log=logs.append):
            pass


def test_stage_flag_parses():
    p = cli.parser()
    assert p.parse_args(["run", "x"]).stage is None
    assert p.parse_args(["run", "x", "--stage"]).stage is True
    assert p.parse_args(["run", "x", "--no-stage"]).stage is False


def test_keep_staged_then_release(tmp_path):
    from pathlib import Path

    from fmrimodels.engines import stage

    home_root, fast_root = tmp_path / "big", tmp_path / "fast" / "airllm"
    rel = Path("models--org--m") / "abc"
    (home_root / rel).mkdir(parents=True)
    (home_root / rel / "layer0.safetensors").write_bytes(b"x" * 10)
    logs = []
    with stage.staged(home_root, rel, fast_root, 0, 0, keep=True, log=logs.append):
        (fast_root / rel / "state.json").write_text("{}")
    assert (home_root / rel / "state.json").exists()  # still copied back
    assert (fast_root / rel / "layer0.safetensors").exists()  # but kept
    assert stage.copies(fast_root) == [(rel, 12)]
    logs.clear()
    with stage.staged(home_root, rel, fast_root, 0, 0, keep=True, log=logs.append):
        pass
    assert not any(m.startswith("staged") for m in logs)  # second run copies nothing
    (fast_root / rel / "new.bin").write_bytes(b"z")
    assert stage.release(home_root, rel, fast_root, log=logs.append) == 13
    assert (home_root / rel / "new.bin").exists() and stage.copies(fast_root) == []


def test_unstage_parses():
    p = cli.parser()
    assert p.parse_args(["unstage"]).name is None
    assert p.parse_args(["unstage", "llama70b-base"]).name == "llama70b-base"
    assert p.parse_args(["unstage", "--all"]).all is True
    assert p.parse_args(["run", "x", "--no-keep-staged"]).keep_staged is False


def test_staged_links_are_never_copied_back(tmp_path):
    from pathlib import Path

    from fmrimodels.engines import stage

    home_root, fast_root = tmp_path / "big", tmp_path / "fast"
    rel = Path("models--org--m") / "abc"
    (tmp_path / "blob").write_bytes(b"w" * 7)
    (home_root / rel).mkdir(parents=True)
    (home_root / rel / "w.safetensors").symlink_to(tmp_path / "blob")  # a link-mode prepared folder
    with stage.staged(home_root, rel, fast_root, 0, 0, keep=True, log=lambda m: None) as fast:
        staged = fast / rel / "w.safetensors"
        assert staged.read_bytes() == b"w" * 7 and not staged.is_symlink()  # real copy on the fast disk
        (fast / rel / "extra.safetensors").symlink_to(tmp_path / "blob")  # a link made during the run
        (fast / rel / ".coli_usage").write_text("u")
    assert (home_root / rel / "w.safetensors").is_symlink()
    assert not (home_root / rel / "extra.safetensors").exists()
    assert (home_root / rel / ".coli_usage").read_text() == "u"
