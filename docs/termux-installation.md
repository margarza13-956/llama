# Installing and Running Llama 2 on Android with Termux

This guide walks through setting up [Termux](https://termux.dev/) on Android and
preparing an environment to run this repository. Termux is a terminal emulator
and Linux environment for Android that requires no root access.

> **Note on expectations**
> Llama 2 inference in this repository relies on PyTorch and `torch.distributed`
> (`torchrun`). On a phone or tablet you are limited by RAM and the lack of a
> desktop GPU, so this setup is best suited for experimentation with the code,
> tooling, and the smallest models (or quantized variants via community
> projects). For heavier workloads use a Linux/CUDA machine as described in the
> main [README](../README.md).

## 1. Install Termux

Install Termux from a maintained source. **Do not** use the Google Play Store
build — it is deprecated and outdated.

- **F-Droid (recommended):** https://f-droid.org/en/packages/com.termux/
- **GitHub releases:** https://github.com/termux/termux-app/releases

After installing, open Termux and grant it storage access when prompted:

```bash
termux-setup-storage
```

## 2. Update packages and install prerequisites

```bash
# Update the package index and upgrade installed packages
pkg update && pkg upgrade -y

# Core build tools and utilities used by this repo
pkg install -y python git wget clang cmake rust binutils
```

- `wget` is needed by [`download.sh`](../download.sh).
- `clang`, `cmake`, `rust`, and `binutils` help build Python packages that ship
  native extensions.

Termux does not provide `md5sum` by default (used by `download.sh` to verify
checksums). Install the GNU coreutils package to get it:

```bash
pkg install -y coreutils
```

## 3. Clone the repository

```bash
git clone https://github.com/facebookresearch/llama.git
cd llama
```

## 4. Set up a Python environment

Termux ships a recent Python. Create and activate a virtual environment to keep
dependencies isolated:

```bash
python -m venv .venv
source .venv/bin/activate
```

## 5. Install PyTorch on Termux

PyTorch does not publish official Android/Termux wheels, so `pip install torch`
may fail to find a compatible build. Two common approaches:

1. **Community wheels / conda-on-Termux:** Some Termux users install PyTorch via
   community-maintained wheels or a `proot`-based Linux distribution (e.g.
   Ubuntu via `proot-distro`) where standard `pip install torch` works:

   ```bash
   pkg install -y proot-distro
   proot-distro install ubuntu
   proot-distro login ubuntu
   # Inside the Ubuntu guest, follow the standard README steps.
   ```

2. **Build from source:** Advanced users can build PyTorch from source with the
   `clang`/`cmake` toolchain installed above. This is time consuming and memory
   intensive on-device.

Once PyTorch is available, install this repository:

```bash
pip install -e .
```

## 6. Download the models

Request access and a signed download URL from the
[Meta website](https://ai.meta.com/resources/models-and-libraries/llama-downloads/),
then run:

```bash
./download.sh
```

Paste the signed URL when prompted. Keep in mind that model weights are large;
ensure you have enough free storage on the device.

## 7. Run inference

With a model downloaded, run an example. Because a phone typically has a single
compute device, set `--nproc_per_node 1` (valid for the 7B model, whose MP value
is 1):

```bash
torchrun --nproc_per_node 1 example_text_completion.py \
    --ckpt_dir llama-2-7b/ \
    --tokenizer_path tokenizer.model \
    --max_seq_len 128 --max_batch_size 4
```

Lower `--max_seq_len` and `--max_batch_size` if you hit out-of-memory errors.

## Troubleshooting

- **`md5sum: command not found`** — install `coreutils` (`pkg install coreutils`).
- **`pip install torch` fails** — PyTorch has no official Termux wheel; use
  `proot-distro` (step 5) or a community-built wheel.
- **Out-of-memory during inference** — reduce `--max_seq_len` and
  `--max_batch_size`, close other apps, and prefer the smallest model.
- **Build errors compiling native extensions** — ensure `clang`, `cmake`,
  `rust`, and `binutils` are installed, then retry.

## See also

- Main project [README](../README.md)
- [Termux Wiki](https://wiki.termux.com/)
- [llama-cookbook](https://github.com/meta-llama/llama-recipes) for more examples
