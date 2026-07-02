# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

This is a **deprecated**, intentionally minimal reference implementation for loading [Llama 2](https://ai.meta.com/research/publications/llama-2-open-foundation-and-fine-tuned-chat-models/) models and running inference. Active development has moved to the consolidated repos listed at the top of `README.md` (`llama-models`, `PurpleLlama`, `llama-toolchain`, `llama-agentic-system`, `llama-cookbook`). Keep changes small and faithful to the original example; substantial new features belong in `llama-recipes`/`llama-cookbook` per `CONTRIBUTING.md`.

## Setup & Commands

```bash
pip install -e .            # installs the `llama` package + deps (torch, fairscale, fire, sentencepiece)
./download.sh               # download weights + tokenizer.model after receiving a signed URL from Meta
```

Run inference with `torchrun`. `--nproc_per_node` **must** equal the model's model-parallel (MP) degree, which equals the number of `.pth` checkpoint shards in `ckpt_dir` (7B→1, 13B→2, 70B→8):

```bash
torchrun --nproc_per_node 1 example_text_completion.py \
    --ckpt_dir llama-2-7b/ --tokenizer_path tokenizer.model \
    --max_seq_len 128 --max_batch_size 4

torchrun --nproc_per_node 1 example_chat_completion.py \
    --ckpt_dir llama-2-7b-chat/ --tokenizer_path tokenizer.model \
    --max_seq_len 512 --max_batch_size 6
```

Both example scripts expose their CLI via `fire.Fire(main)`, so any `main()` argument becomes a `--flag`.

There is **no test suite, linter config, or CI** in this repo despite the checklist in `CONTRIBUTING.md`. Do not claim tests pass — there are none to run. Requires a CUDA GPU: the code hardcodes `.cuda()`, `torch.cuda.set_device`, and the `nccl` distributed backend, so it cannot run on CPU-only machines.

## Architecture

The `llama` package is three files, plus two example entry points at the repo root.

- **`llama/model.py`** — the Transformer. Key Llama-specific details: pre-normalization with `RMSNorm`, rotary position embeddings (`precompute_freqs_cis` / `apply_rotary_emb`, computed via complex numbers), `SwiGLU` feed-forward (`FeedForward.w1/w2/w3`), and grouped-query attention via `n_kv_heads` + `repeat_kv`. All linear/embedding layers are **fairscale model-parallel layers** (`ColumnParallelLinear`, `RowParallelLinear`, `ParallelEmbedding`), which is why MP size must match the shard count.
- **`llama/generation.py`** — the `Llama` class (loading + sampling loop) and public `text_completion` / `chat_completion` APIs. `Llama.build` initializes the distributed process group, loads the shard for this rank, and reads hyperparameters from `params.json` in `ckpt_dir`. `generate()` is the autoregressive loop using nucleus (`top_p`) sampling via `sample_top_p`.
- **`llama/tokenizer.py`** — thin `Tokenizer` wrapper over a SentencePiece model; `encode` takes explicit `bos`/`eos` flags.

### KV cache and positions (read before touching attention/generation)

Attention layers pre-allocate `cache_k`/`cache_v` sized to `max_batch_size × max_seq_len`, and `forward` takes a `start_pos`. `generate()` drives this: the first call processes the full prompt, then each step feeds a single new token at the next `start_pos`. `Transformer.forward` only builds a causal `mask` when `seqlen > 1` (i.e. the prompt pass); single-token steps attend to the whole cache. `freqs_cis` is precomputed for `max_seq_len * 2` positions to allow position dynamism.

### Chat prompt format (safety-relevant)

`chat_completion` in `generation.py` encodes dialogs into the required control-token format: `[INST]`/`[/INST]` around user turns and `<<SYS>>`/`<</SYS>>` around a leading system message, with `strip()` applied to every turn. Dialog roles must alternate user/assistant (optionally leading with `system`) and end on a `user` turn — enforced by assertions. Per the token-sanitization fix in `UPDATES.md`, any prompt containing the `SPECIAL_TAGS` is flagged `unsafe` and its response is replaced with `UNSAFE_ERROR` rather than generated. Preserve this behavior when editing prompt construction.

## Conventions

- Every source file carries the Meta copyright / Llama 2 Community License header — keep it on new files.
- Type hints throughout; public methods use verbose Google-style docstrings. Match that style.
- Model hyperparameters live in `ModelArgs` (`model.py`) and are populated from the checkpoint's `params.json`; `vocab_size` is filled in from the tokenizer at load time.
