# Big models for fMRI: what this Mac can and cannot do

December 2026, M1 Max with 32 GB. This note covers what the AirLLM and colibri engines make possible for
the InnerSpeech analyses, with the numbers measured so far and the estimates built on them. Estimates are
marked as such.

## The short answer

Yes, this laptop can run large models. Just slowly, and each engine gives something different.

- **Llama-3.1-70B runs and gives hidden states.** This is the useful one for encoding models. Each batch of
  stimuli takes about 150 s, so a whole stimulus set is a one-off job of roughly half an hour to a few hours.
  After that the features are cached and never recomputed.
- **Qwen3.8 (176B) runs, but gives only text and surprisal,** at about 1 token per second. No hidden states.
- **Too big or not supported here:** Kimi-K3 (1.4 TB), Ergo, Qwen4-35B, Llama 4 Scout.
- **What it cannot do:** train or fine-tune these models, or run them fast enough for anything live during a
  scan.

For the work this project does (extract features once, then fit regressions), big models work here now.

## How much slower than proper hardware

"Proper hardware" here means data-centre GPUs that hold the whole model in memory, for example two H100s
(80 GB each) for Llama-3.1-70B. The Mac numbers are measured; the GPU numbers are estimates from published
specs and typical throughput, not measured by us.

| job | this Mac (streaming from the SSD) | proper GPUs (estimate) | how much slower |
|---|---|---|---|
| 70B hidden states, 10k tokens of stimuli | ~15-30 min | ~2-5 min, mostly loading the model; the computing itself takes seconds | ~5-15x for a one-off job; hundreds of times for the computing alone |
| 70B hidden states, one small batch (8 stimuli, 96 tokens) | 149 s | well under 1 s once loaded | ~thousands of times |
| 70B generating text | ~150 s per token (every token streams all 131 GB) | ~25-40 tokens/s | ~thousands of times |
| Qwen3.8 generating text | 1.05 tokens/s | ~50-150 tokens/s (4 H100s or 2 H200s) | ~50-150x |
| Qwen3.8 surprisal, 10k tokens | not measured; under ~3 hours | under a minute once loaded | ~hundreds of times |

The pattern: the Mac is slower by a huge factor on every forward pass, because it reads the weights from disk
each time instead of keeping them in memory. For a one-off feature extraction that gap matters less, because
on real GPUs most of the time is loading the model anyway. Generating text, which needs one pass per token, is
where the Mac is hopeless.

Cost for comparison: renting two H100s costs very roughly $5-10 an hour, so a one-off 70B feature extraction
in the cloud is a few dollars. fmm can run a model on Modal (`fmm run --modal`); `fmm hidden` cannot use Modal
yet.

## Summary

- **Encoding models with 70B features: yes.** Extracting Llama-3.1-70B hidden states for a stimulus set is
  a one-off job of tens of minutes to a few hours. The ridge regression afterwards is cheap.
- **Surprisal from a 176B model: probably.** Qwen3.8-Flash-Next gives per-token logprobs through colibri.
  It gives no hidden states.
- **Training or fine-tuning a big LLM on fMRI data: no, not on this machine.** Both engines run models
  forward only. Fine-tuning needs a small model (3B, perhaps 8B) or rented GPUs.
- **Real-time use during a scan: no.** These engines are for offline analysis.

## Measured

| model | engine | what it gives | measured |
|---|---|---|---|
| Llama-3.2-3B | transformers / AirLLM | hidden states | identical files from both engines; batched vs alone within 0.14% |
| Llama-3.1-70B (base) | AirLLM, staged | hidden states, all 81 layers | 8 stimuli x 12 tokens in one batch: 149 s, model load 12 s |
| Qwen3.8-Flash-Next (176B MoE, FP8) | colibri, staged | text, per-token logprobs | load 7 s; 30 generated tokens at 1.05 tok/s (0.06 tok/s from the USB drive) |

Staging means copying the engine's files to the internal SSD before the run. It is what makes these
speeds possible. The first staged run pays for the copy: about 17 min for the 70B (131 GB) and about 35 min
for Qwen3.8 (173 GB). Later runs reuse the kept copy (`stage.keep`; `fmm unstage` frees it).

## 1. Encoding models (the realistic use)

The pipeline is the one already used with 3B and 8B: stimulus text, then LLM hidden states per layer,
then ridge regression onto voxel responses, then evaluation on held-out runs. Only the first step needs
the big model, and `fmm hidden` caches its output, so it runs once per model, stimulus set and pooling.

**Time (estimate).** AirLLM streams every layer from disk once per forward pass. That costs about 150 s per
batch from the SSD, whatever the batch holds. A batch holds up to `--batch-tokens` (default 4096) padded
tokens. Compute on top of that grows with the number of tokens and has not been measured past 96 tokens.

- Lower bound: about 150 s per 4096 tokens, so 10k tokens is about 3 batches, under 10 min.
- Upper bound guess: 70B needs about 140 GFLOP per token. At a few TFLOP/s on the M1 Max GPU that is about
  20-40 tokens/s, so 10k tokens could take 5-10 min of compute on top, or more if MPS is slower than assumed.
- For a typical inner-speech set (a few hundred sentences, 5-10k tokens): roughly 15-30 min, a few hours at
  worst. One run on the real stimuli settles it.

**Storage (measured).** Hidden states are saved in float16: 2 bytes x hidden size x layers.

| model | hidden x states | per token, all layers | per stimulus, `--pool mean` |
|---|---|---|---|
| Llama-3.2-3B | 3072 x 29 | 0.18 MB | 0.18 MB |
| Llama-3.1-8B | 4096 x 33 | 0.27 MB | 0.27 MB |
| Llama-3.1-70B | 8192 x 81 | 1.33 MB | 1.33 MB |

10k tokens of 70B with `--pool tokens` and all layers is about 13 GB. With `--pool mean` or `last`, or a
`--layers` subset, it is small.

**Fitting.** Ridge on 8192-dimensional features, one layer at a time, fits easily in 32 GB for a typical
number of TRs and voxels. The features must be aligned to the TRs (word timings, HRF) exactly as for 3B/8B;
nothing about that changes with size.

**What it answers.** The project's earlier result was that Llama-3.1-8B ties 3B on the semantic read. That
makes a gain from 70B uncertain, but the test is now cheap. Comparing 3B, 8B and 70B, same base family,
same pooling, same layers by relative depth, answers whether scale helps for inner speech.

## 2. Surprisal from Qwen3.8 (likely workable)

colibri returns logprobs for the prompt tokens (`echo` + `logprobs`), which gives per-token surprisal, a
standard one-dimensional regressor for prediction effects. Scoring a prompt only needs the forward pass over
it, which should be faster than generating at 1 tok/s, but this has not been measured. Worst case, 10k tokens
at about 1 tok/s is about 3 hours. fmm's `run` reports the first few logprobs; a scoring command that saves
surprisal per stimulus does not exist yet.

The same is possible with DeepSeek-V4-Flash (149 GB, also colibri) if it is downloaded.

## 3. Training or fine-tuning on fMRI (not here)

- AirLLM and colibri only run models forward. Neither supports the backward pass that training needs.
- Full fine-tuning of a 70B model needs roughly 1 TB of memory for weights, gradients and optimizer
  states.
- LoRA on 70B would still stream 131 GB forward and backward on every step: minutes per step, weeks for a
  useful run.
- What fits: LoRA or brain-tuning on Llama-3.2-3B locally (about 6 GB of weights in bf16, comfortable in
  32 GB). 8B (about 16 GB) is tight but may work with small batches.
- Larger models: rented GPUs. fmm's `--modal` path runs models on Modal and is the starting point.

## 4. Real time (no)

At about 150 s per batch (70B) or about 1 tok/s (Qwen3.8), neither can keep up with a TR of about 2 s.
Real-time decoding during a scan would need a small model on transformers.

## Next steps

1. Run `fmm hidden llama70b-base <stimuli>` on the real stimulus set to measure the actual time per batch
   at full batch size.
2. Choose pooling and layers before a full run: `--pool mean` and a layer subset keep storage small.
3. Fit the same encoding model on 3B, 8B and 70B features and compare held-out prediction.
4. If surprisal is wanted, add a scoring command that saves per-token logprobs from colibri.
