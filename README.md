# fMRIModels

`fmm` gets the Inner Speech project's pretrained models onto a machine and running. It lists the Hugging Face
models the account has liked, downloads all of them or the ones you pick, and runs any of them once to prove it
works, either on this machine or on a Modal cloud GPU. Everything it needs is in `config.yaml`.

## New machine

```bash
git clone ... && cd fMRIModels      # or copy the folder
./bootstrap.sh                      # installs uv, the environment, creates config.yaml, runs `fmm doctor`
```

The first run creates `config.yaml` from `config.example.yaml`. Fill in `hf.token`, the Modal tokens (or run
`uv run modal setup`), and set `cache_dir` to the disk that should hold the weights. Then run `./bootstrap.sh`
again. `./bootstrap.sh --no-run` skips torch/transformers, for a machine that only downloads.

`config.yaml` holds tokens: it is mode 600 and listed in `.gitignore`. fmm refuses to read it if others can.

## Commands

| command | what it does |
|---|---|
| `fmm doctor` | packages, device (cuda / mps / cpu), RAM, free disk, how big a model fits, HF token, Modal |
| `fmm likes` | liked models: task, download size, gated, license, and whether config.yaml has them |
| `fmm likes --add` | appends liked models missing from config.yaml (download: false), keeping its comments |
| `fmm list [--check] [--modal]` | configured models, their download size, what's local; `--check` gated access, `--modal` what the volume holds |
| `fmm info NAME` | one model: license, params, files to fetch, local path |
| `fmm download NAME... \| --all \| --liked` | shows the plan, then asks. `--dry-run`, `--yes`, `--force` (ignore size limits), `--modal` (into the volume) |
| `fmm run NAME` | loads it and runs it once: generates text, or `--hidden` prints per-layer hidden-state shapes |
| `fmm run NAME --engine airllm\|colibri` | runs it through a low-memory engine (see Engines); the default `auto` picks one when the model doesn't fit |
| `fmm run NAME --stage` | airllm/colibri: run from a copy on the internal disk, files stay on the big drive at rest |
| `fmm hidden NAME STIMULI` | hidden states for a file of stimuli, batched and cached on disk (see Hidden states) |
| `fmm unstage [NAME \| --all]` | list copies kept on the internal disk (`stage.keep`, `--keep-staged`), or copy one back and free it |
| `fmm engines` | which engine can run each downloaded model here, and which `fmm run` would use |
| `fmm run NAME --modal [--gpu H100]` | the same on a Modal GPU, for models too big for this machine |
| `fmm path NAME` | the local folder, for scripts |
| `fmm remove NAME` | deletes it from the local cache |

`NAME` is a short name from `config.yaml` (`gpt1`, `llama3b`, ...) or any `org/repo` id.
Run commands as `uv run fmm ...`, or activate `.venv` first.

## How it decides what to fetch

- `download: true` models are the set `--all` gets: GPT-1, Llama-3.2-3B and CrisperWhisper.
- Only the files a model needs are fetched: `allow_patterns` (safetensors, configs, tokenizer), skipping
  `ignore_patterns` (duplicate `original/*.pth`, ONNX, GGML/GGUF, TF/Flax). Repos with no safetensors also get
  `*.bin` / `*.pt` / `*.pth`. A model can set its own `allow_patterns` (Kokoro uses `["*"]`).
- `limits.max_download_gb` (200) skips bigger repos and `limits.min_free_gb` (50) keeps disk free, unless `--force`.
- Gated repos without access are skipped, with a note to request access on huggingface.co.
- `fmm run` checks the weights fit (about 70% of RAM on Apple silicon, 80% on CPU, total VRAM on CUDA).
  If they don't, it runs them through AirLLM or colibri (below), or suggests `--modal` if neither can.

## Engines: models bigger than memory

`fmm run` has three ways to run a model on this machine (`engine:` in config.yaml, a model's own `engine:`, or
`--engine`). `auto` uses transformers when the weights fit, otherwise the first low-memory engine that can run it.

| engine | how | runs | gives |
|---|---|---|---|
| transformers | whole model in memory | any transformers checkpoint that fits | text, hidden states |
| airllm | [AirLLM](https://github.com/lyogavin/airllm): one decoder layer in memory at a time, read from disk | Llama-style checkpoints (Llama, Mistral, Qwen2/3): `model.embed_tokens` / `model.layers` / `model.norm` | text (slow: every token re-reads every layer), hidden states identical to transformers |
| colibri | [colibri](https://github.com/JustVugg/colibri): C engines that keep hot MoE experts in RAM and stream the rest | Qwen3 / Qwen3.5 (converted once), DeepSeek V4 (as is); no Llama, Qwen2 or GPT | text, prompt logprobs; no hidden states |

AirLLM (`uv sync --extra run --extra lowmem`): the first run splits the model into one file per layer, about one
more copy of the weights, under `airllm.shards_dir` (default `airllm/` beside the cache folder, same disk); later
runs reuse it. On macOS fmm uses AirLLM's torch class on MPS, not its MLX backend (Llama only, no hidden states).
Llama-3.2-3B: split 4 min, `--hidden` forward 80 s cold; generating 0.01 tok/s from the USB drive, 0.14 tok/s staged.

colibri is built by hand once, then `colibri.home` set in config.yaml:

```bash
brew install libomp
git clone https://github.com/JustVugg/colibri ~/colibri
make -C ~/colibri/c qwen36
make -C ~/colibri/c qwen38   # only for Qwen3.8-Flash-Next
```

A colibri run prepares the model once into `colibri.models_dir`, starts `coli serve` on `colibri.port`, sends one
completion, and stops the server (its log is next to the prepared folder). Extra `coli serve` flags go in
`colibri.serve_args`. A model colibri reads as it is (DeepSeek-V4, Qwen3.8) is linked, not copied; staging copies
the real weights to the internal disk. Families colibri has that fmm doesn't
prepare yet (GLM, Kimi, OLMoE, MiMo, ...) need colibri's own converter; `fmm engines` says which.
Qwen3-0.6B: converted in 33 s (1.4 GB), 45-60 tok/s on CPU, same greedy text as transformers; prompt logprobs
within about 0.3 nats of transformers except the first token.

### Staging: files on the big drive, runs on the internal disk

AirLLM's split layers and colibri's prepared models live on the big drive (beside the Hugging Face cache), but both
engines re-read them on every pass, and the USB drive reads at ~160 MB/s. `fmm run NAME --stage` (or
`stage.enabled: true`) copies that folder to `stage.dir` (default `~/.cache/fmm/stage`, internal SSD) for the
run, copies new or changed files back afterwards, and deletes the internal copy (`--keep-staged` leaves it).
A first split or conversion is written straight to the internal disk, then copied back. The Hugging Face
snapshot is never moved. Llama-3.2-3B through AirLLM, 5 tokens: 388 s from the drive, 36 s staged (plus about
40 s to copy 6 GB each way). transformers runs are never staged: they read the weights once into memory.

What is cached where: the split (or conversion) happens once and lives on the big drive for good; only the copy
to the internal disk repeats on each staged run. To skip that too, keep the copy between runs with
`stage.keep: true` (or `--keep-staged` for one run). Kept copies sit under `stage.dir/<engine>/`; `fmm unstage`
lists them, and `fmm unstage NAME` (or `--all`) copies anything new back to the big drive and deletes them.

### Big models: what runs where

Checked on the M1 Max (32 GB) in December 2026, against each repo's config.json and weight index. None of the
parked models gives hidden states on this machine; the project's own result (Llama-3.1-8B ties 3B on the
semantic read) also makes a gain from size unlikely.

What these engines make possible for the fMRI analyses (encoding models with 70B features, surprisal, why
fine-tuning stays off this machine), with timing and storage estimates: [docs/big-models-for-fmri.md](docs/big-models-for-fmri.md).

| config name | repo | download | runs here? | notes |
|---|---|---|---|---|
| `llama70b-base` | meta-llama/Llama-3.1-70B | 131 GB (+131 GB split) | yes, airllm, staged | the only 70B base; split once (15 min). `fmm hidden`, 8 stimuli in one batch: 149 s once staged (the first staged run adds ~17 min to copy 131 GB to the internal disk) |
| `llama70b` | meta-llama/Llama-3.3-70B-Instruct | 131 GB | would, through airllm | parked: there is no 3.3 base; only useful as a base-vs-instruct comparison with `llama70b-base` |
| `qwen4-35b` | Qwen/Qwen4-35B-A3B | 106 GB | no: `--modal` | `qwen4_moe`; weight names are not airllm's layout, colibri has no engine for it |
| `llama4-scout` | meta-llama/Llama-4-Scout-17B-16E-Instruct | 202 GB | no: `--modal` (H100) | multimodal `llama4`; not airllm's layout, colibri has no Llama engine |
| `deepseek-v4-flash` | deepseek-ai/DeepSeek-V4-Flash | 149 GB | text and logprobs only, colibri | colibri reads the official files as they are; logprobs give surprisal, no hidden states |
| `qwen38` | Qwen/Qwen3.8-Flash-Next-FP8 | 173 GB | yes, colibri: text and logprobs only | `qwen4_exp`: 176B total, ~6B active, hybrid DeltaNet + 512-expert MoE; colibri's `qwen38` engine reads the FP8 files as they are (fmm links them). Staged on the internal disk: loaded in 7 s, 30 tokens at 1.05 tok/s (0.06 tok/s from the USB drive); the first staged run adds ~35 min to copy 173 GB. BF16 repo is 360 GB |
| `kimi-k3` | moonshotai/Kimi-K3 | 1.4 TB | no | colibri has an engine, but streaming 1.4 TB from the USB drive is not practical; transformers does not know `kimi_k3` |
| `ergo` | Amazon-FMR/Ergo | 583 GB | no | not practical for hidden states |

## Hidden states for stimuli

`fmm hidden NAME stimuli.txt` runs a file of stimuli (one per line, or a `.tsv`/`.csv` with a `text` column and
an optional `id` column) through transformers or AirLLM and saves each stimulus's hidden states once:

    <hidden.dir>/<models--org--repo>/<revision>/<pool>/<hash of text>.safetensors

`hidden.dir` defaults to a `hidden` folder beside the Hugging Face cache (on the big drive). Tensors are named
`layer.000` (embeddings) to `layer.NNN` (last layer; for Llama-style models transformers applies the final norm
to it). The file's metadata holds the text, `input_ids` and `tokens` (JSON). A `manifest-<stimuli>.tsv` beside
the files (or `--manifest PATH`) maps each id to its file.

- `--pool tokens` (default) keeps every token, `(n_tokens, hidden)`; `mean` averages the non-special tokens
  and `last` keeps the last token, `(hidden,)` each. Llama-3.1-70B stores ~1.3 MB per token for all 81 layers.
- `--layers all` (default), or e.g. `0,20-40,-1`.
- `--batch-tokens 4096`: padded tokens per forward pass. AirLLM reads every layer once per pass however
  much the batch holds, so big batches are what make it practical. Stimuli are batched shortest first and padded
  on the right, which with causal attention leaves each stimulus's states as if it ran alone.
- A stimulus already saved for the same model and pool is read, not computed; if every stimulus is saved the
  model is never loaded. Asking for layers a file lacks computes them and adds them to it. The cache does not
  record the engine: transformers and AirLLM give the same states.

Checked on Llama-3.2-3B, 8 stimuli: AirLLM and transformers gave identical files; one batch of 8 vs each
stimulus alone differed by at most 0.14% (float16 rounding). A second run read everything from the cache in 2 s.

## Modal

Weights go into the Modal volume `fmm-models` as plain files (`/<org>/<name>`) and stay there, so each model
downloads once. `fmm download NAME --modal` fetches from a CPU container (no GPU billed). `fmm run NAME --modal`
then starts a GPU container (`modal.gpu` in config, or `--gpu`) that runs the same smoke test as locally. The
container's Python version matches the local one, which Modal requires.

## Layout

| file | what |
|---|---|
| `cli.py` | the `fmm` command: one `cmd_<name>` function per subcommand, `--modal` where it applies |
| `config.py` | loads config.yaml; `cfg.section("<name>")` gives a module its own section |
| `hub.py` | Hugging Face: likes, sizes, access, download, local cache |
| `runner.py` | device and dtype choice, memory check, `smoke()` (runs locally and in Modal containers) |
| `engines/` | `choose()` an engine for a snapshot; `airllm.py` and `colibri.py` run it the low-memory ways; `stage.py` copies their files to the internal disk for a run |
| `hidden.py` | `fmm hidden`: stimuli files, batching, the per-stimulus safetensors cache, manifests |
| `modal.py` | Modal: settings (`modal:` in config.yaml), volume listing, remote download and run |

Another cloud provider would be one more file like `modal.py` (`check`, `where`, `stored`, `download`, `run`),
its own section in config.yaml, and a flag in `cli.py`.

## From other projects

```python
from fmrimodels import model_path
path = model_path("llama3b")       # downloads on first use
model = AutoModelForCausalLM.from_pretrained(path)
```

Or set `HF_HUB_CACHE` to `cache_dir` and use repo ids as usual.

## Not transformers models

Kokoro (TTS) and faster-whisper (CTranslate2) download fine, but `fmm run` only says where the files are: use
the `kokoro` and `faster-whisper` packages to run them.

## Tests

```bash
uv run --group dev pytest
```
