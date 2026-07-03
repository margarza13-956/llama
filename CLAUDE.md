# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This is the **(deprecated) Llama 2** repository — a minimal reference implementation for loading Llama 2 pretrained/fine-tuned checkpoints and running inference. Meta has since consolidated development into other repos (`llama-models`, `PurpleLlama`, `llama-toolchain`, `llama-agentic-system`, `llama-cookbook`). Treat this codebase as a small, stable example rather than an actively evolving framework; per `CONTRIBUTING.md`, new features/platforms/use cases belong in `llama-recipes` (now `llama-cookbook`), while this repo takes only bug fixes and core-model improvements.

## Setup and commands

```bash
pip install -e .        # editable install; deps: torch, fairscale, fire, sentencepiece
```

Inference is launched with `torchrun`, not a plain `python` invocation, because the model uses fairscale model parallelism and expects a distributed process group. `--nproc_per_node` **must** equal the model-parallel (MP) size, which equals the number of `*.pth` checkpoint shards in `ckpt_dir`:

| Model | MP / `--nproc_per_node` |
|-------|-------------------------|
| 7B    | 1 |
| 13B   | 2 |
| 70B   | 8 |

```bash
# Chat (fine-tuned) models
torchrun --nproc_per_node 1 example_chat_completion.py \
    --ckpt_dir llama-2-7b-chat/ --tokenizer_path tokenizer.model \
    --max_seq_len 512 --max_batch_size 6

# Pretrained (text-completion) models
torchrun --nproc_per_node 1 example_text_completion.py \
    --ckpt_dir llama-2-7b/ --tokenizer_path tokenizer.model \
    --max_seq_len 128 --max_batch_size 4
```

Entry-point args are parsed by `fire`, so any `main()` parameter is a `--flag`. Weights are gated: `./download.sh` prompts for a signed URL (from Meta) and downloads shards + `tokenizer.model` + `params.json`. There is **no test suite, linter config, or CI in the repo** despite what `CONTRIBUTING.md` implies — do not assume `pytest`/lint commands exist. A CUDA GPU is required (`torch.cuda.set_device`, `HalfTensor` defaults are hard-coded); the code cannot run on CPU as written.

## Architecture

Three source files under `llama/`, re-exported from `llama/__init__.py`:

- **`model.py`** — the Transformer. Standard Llama 2 decoder-only stack: `Transformer` → N × `TransformerBlock` (pre-norm: `RMSNorm` → `Attention` → residual → `RMSNorm` → `FeedForward` → residual) → final `RMSNorm` → output projection. Key details:
  - **Rotary position embeddings (RoPE)**: `precompute_freqs_cis` builds complex-exponential frequencies (over `max_seq_len * 2` — deliberately, to allow length dynamism), applied in `apply_rotary_emb`.
  - **Grouped-query attention (GQA)**: `n_kv_heads` may be < `n_heads`; `repeat_kv` expands KV heads to match query heads (used by 70B).
  - **KV cache**: `Attention` preallocates `cache_k`/`cache_v` sized `(max_batch_size, max_seq_len, n_local_kv_heads, head_dim)`. This is why `max_batch_size`/`max_seq_len` are fixed at build time and bound GPU memory.
  - **Model parallelism**: all major linears are fairscale `ColumnParallelLinear`/`RowParallelLinear` and embeddings are `ParallelEmbedding`, sharded across ranks. Per-rank head counts are `n_heads // model_parallel_size`.
  - `ModelArgs` holds config; `dim`, `n_layers`, `n_heads`, etc. come from each checkpoint's `params.json` (merged with runtime `max_seq_len`/`max_batch_size`). `vocab_size` is `-1` until set from the tokenizer.

- **`generation.py`** — the `Llama` inference wrapper and the primary API surface.
  - `Llama.build(...)` initializes the NCCL process group + fairscale model parallel, asserts `model_parallel_size == len(checkpoints)`, loads the shard for this rank, sets `vocab_size` from the tokenizer, and constructs the `Transformer`.
  - `generate(...)` is the core autoregressive loop: pads prompts into a `(bsz, total_len)` tensor, does incremental forward passes advancing `prev_pos`, and samples via `sample_top_p` (nucleus) when `temperature > 0`, else greedy argmax. Supports `logprobs` and `echo`. Stops when all sequences hit EOS.
  - `text_completion(...)` and `chat_completion(...)` wrap `generate` with tokenization/detokenization.

- **`tokenizer.py`** — thin `Tokenizer` over SentencePiece (`tokenizer.model`), exposing `encode(s, bos, eos)` / `decode(t)` and `bos_id`/`eos_id`/`pad_id`.

## Chat prompt format & safety (important)

`chat_completion` builds prompts with a strict template — changing it silently degrades model quality:

- Instruction turns are wrapped `[INST] ... [/INST]`; an optional leading `system` message is folded into the first user turn between `<<SYS>>\n ... \n<</SYS>>\n\n`.
- Roles must alternate `user`/`assistant` (optionally starting with one `system`), and the **last message must be `user`** — both are asserted.
- Each prior (prompt, answer) pair is encoded with `bos=True, eos=True`; contents are `.strip()`ed to avoid double spaces.
- **Prompt-injection guard**: if any message contains a `SPECIAL_TAG` (`[INST]`, `[/INST]`, `<<SYS>>`, `<</SYS>>`), that dialog's output is replaced with `UNSAFE_ERROR`. This sanitization (see `UPDATES.md`, 8/7/23) is intentional — preserve it when editing the chat path. Note also that per that update the default recommendation is **no** system prompt.

When touching the generation or model code, keep the KV-cache indexing, `start_pos` bookkeeping, and the causal mask construction (which accounts for cached length) consistent — these three move together and are the easiest place to introduce subtle correctness bugs.
