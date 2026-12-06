import sys

from fmrimodels import cli
from fmrimodels import config as C
from fmrimodels import modal as M


def test_modal_settings_from_config_section():
    s = M.settings(C.load(C.EXAMPLE_CONFIG))
    assert s.volume == "fmm-models" and s.gpu == "H100" and s.environment is None


def test_import_does_not_import_sdk(monkeypatch):
    monkeypatch.delitem(sys.modules, "modal", raising=False)
    monkeypatch.delitem(sys.modules, "fmrimodels.modal", raising=False)
    monkeypatch.delitem(sys.modules, "fmrimodels.cli", raising=False)
    import fmrimodels.cli  # noqa: F401

    assert "modal" not in sys.modules


def test_sizes_by_repo():
    entries = [("/org/a/config.json", 10), ("/org/a/sub/w.safetensors", 90), ("/org/b/x", 5),
               ("/.cache/junk/x", 7), ("/org/a/.cache/huggingface/y", 3), ("/top.txt", 1)]
    assert M.sizes_by_repo(entries) == {"org/a": 100, "org/b": 5}


def test_every_command_parses():
    p = cli.parser()
    for argv in (["doctor"], ["likes"], ["list", "--modal"], ["info", "gpt1"], ["download", "--all", "--dry-run"],
                 ["run", "gpt1", "--modal", "--gpu", "T4"], ["path", "gpt1"], ["remove", "gpt1"]):
        a = p.parse_args(argv)
        assert callable(getattr(cli, f"cmd_{a.cmd}"))
