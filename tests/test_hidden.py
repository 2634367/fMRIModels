import json
from types import SimpleNamespace

import pytest

from fmrimodels import cli
from fmrimodels import hidden as H


def test_read_stimuli(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("I said yes\n\nI said no\n")
    assert H.read_stimuli(f) == [("1", "I said yes"), ("3", "I said no")]
    t = tmp_path / "s.tsv"
    t.write_text("id\ttext\na\tone\nb\ttwo\n")
    assert H.read_stimuli(t) == [("a", "one"), ("b", "two")]
    t.write_text("id\ttext\na\tone\na\ttwo\n")
    with pytest.raises(SystemExit, match="unique"):
        H.read_stimuli(t)


def test_parse_layers_and_batches():
    assert H.parse_layers("all", 4) == [0, 1, 2, 3, 4]
    assert H.parse_layers("0,2-3,-1", 4) == [0, 2, 3, 4]
    with pytest.raises(SystemExit):
        H.parse_layers("9", 4)
    assert H.batches([5, 1, 3, 2], 6) == [[1, 3], [2], [0]]  # shortest first, size x longest <= 6
    assert H.batches([10], 4) == [[0]]  # a stimulus longer than the budget still runs alone


class Tok:
    pad_token_id, eos_token, all_special_ids = None, "</s>", [1]

    def __call__(self, t):
        return {"input_ids": [1] + [2 + (ord(c) % 7) for c in t.split()[0]] + [9] * (len(t.split()) - 1)}

    def convert_ids_to_tokens(self, ids):
        return [str(i) for i in ids]

    @property
    def pad_token(self):
        return None

    @pad_token.setter
    def pad_token(self, v):
        self.pad_token_id = 0


def fake_model(n_layers=3):
    import torch

    def run(input_ids, attention_mask, output_hidden_states, use_cache):
        x = torch.nn.functional.one_hot(input_ids, 10).float().cumsum(1)  # causal: position i sees 0..i
        return SimpleNamespace(hidden_states=tuple(x * (k + 1) for k in range(n_layers + 1)))
    return run


def test_extract_batches_caches_and_merges(tmp_path):
    from safetensors import safe_open

    snap = tmp_path / "models--org--m" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"num_hidden_layers": 3}))
    items = [("a", "alpha beta"), ("b", "go"), ("c", "delta e f g")]
    calls = []

    def load():
        calls.append(1)
        return fake_model(), Tok(), "cpu"

    dest = tmp_path / "out"
    rows = H.extract(load, snap, items, dest, "0,-1", "tokens", batch_tokens=100, log=lambda *_: None)
    assert [r["status"] for r in rows] == ["computed"] * 3 and len(calls) == 1
    alone = H.extract(load, snap, [("c", "delta e f g")], tmp_path / "alone", "0,-1", "tokens", 100,
                      log=lambda *_: None)
    with safe_open(rows[2]["file"], "pt") as f1, safe_open(alone[0]["file"], "pt") as f2:
        assert sorted(f1.keys()) == ["layer.000", "layer.003"]
        assert f1.get_tensor("layer.003").shape == (9, 10)  # padding removed (BOS + 5 + 3 tokens)
        assert (f1.get_tensor("layer.003") == f2.get_tensor("layer.003")).all()  # batched == alone
        assert json.loads(f1.metadata()["tokens"])[0] == "1"
    calls.clear()
    again = H.extract(load, snap, items, dest, "-1", "tokens", 6, log=lambda *_: None)
    assert [r["status"] for r in again] == ["cached"] * 3 and not calls  # no model load at all
    more = H.extract(load, snap, items, dest, "1", "tokens", 6, log=lambda *_: None)
    assert [r["status"] for r in more] == ["computed"] * 3
    with safe_open(more[0]["file"], "pt") as f:
        assert sorted(f.keys()) == ["layer.000", "layer.001", "layer.003"]  # merged into the cached file
    mean = H.extract(load, snap, items[:1], tmp_path / "mean", "-1", "mean", 6, log=lambda *_: None)
    with safe_open(mean[0]["file"], "pt") as f:
        assert f.get_tensor("layer.003").shape == (10,)


def test_hidden_command_parses():
    a = cli.parser().parse_args(["hidden", "llama70b-base", "stim.txt", "--pool", "mean", "--layers", "-1"])
    assert (a.name, a.stimuli, a.pool, a.layers, a.batch_tokens) == ("llama70b-base", "stim.txt", "mean", "-1", 4096)
