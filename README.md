# Jeb

Experimental masked language model and decision head training, managed with [uv](https://docs.astral.sh/uv/).

## Setup

Install uv on Windows (PowerShell):

```powershell
winget install --id astral-sh.uv --exact
```

On macOS:

```sh
brew install uv
```

Open a new terminal after installing uv. Clone this repository, change into its root directory, then run on either platform:

```sh
uv sync --locked
```

uv downloads Python 3.14 if needed and creates a local `.venv`. Do not copy the macOS virtual environment to Windows. Dependencies are declared in `pyproject.toml` and resolved in `uv.lock`; keep both in version control. No environment activation is necessary when using `uv run`.

Windows uses the CUDA 13.0 build of PyTorch for NVIDIA GPUs (64-bit x86 Windows). Install an NVIDIA driver that supports CUDA 13.0; the PyTorch wheel includes its CUDA runtime, so a separate CUDA toolkit is not required for these scripts. macOS uses the regular PyTorch build with MPS support. Scripts fall back to CPU when no supported GPU is available.

Verify the environment without downloading models or datasets:

```sh
uv run --locked python -m unittest discover -s tests
```

Check CUDA on Windows:

```sh
uv run --locked python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU available:', torch.cuda.is_available())"
```

In VS Code, select the interpreter inside `.venv` (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on macOS).

## Run

Run from the repository root:

```sh
uv run --locked python train_mlm.py
uv run --locked python test_mlm.py
```

Training streams FineWeb from Hugging Face and saves `jeb_mlm.pt` in the repository root. On CUDA it uses BF16 autocast when supported, otherwise FP16 autocast with gradient scaling; model weights and checkpoints remain FP32. On M1/MPS, training uses BF16 autocast on macOS 14+ or FP16 with MPS gradient scaling on older macOS versions. CPU training stays FP32. MPS masking runs on CPU to avoid its tensor-dependent GPU synchronization; gradients are cleared before the forward pass, and losses stay on-device until logging. Model weights and checkpoints remain FP32 on all devices. The current token budget is 500 million tokens, so this is a long-running job. Inference requires that checkpoint. First-time tokenizer/model downloads and streamed training require internet access.

CUDA training automatically calibrates batch size at every startup using `src/batch_calibration.py`; no manual batch-size edits are needed. Synthetic full-length MLM forward/backward and AdamW steps use the training precision, two warmup steps and three timed steps per candidate. Calibration searches up to 1024 sequences, rejecting OOMs and batches whose peak reserved memory exceeds the available VRAM budget. It reserves 10% of total VRAM (at least 256 MiB) and probes 20% prediction targets rather than training's 15% to allow for logit-size fluctuations. Among tested safe batches, it chooses the smallest within 5% of the best measured tokens/sec, avoiding unnecessary memory use once throughput plateaus. Probe optimizer updates have zero learning rate; weights, training optimizer state, RNG state, and module modes are preserved. Calibration does not download or consume training data, and its time is excluded from training statistics. CPU/MPS retain a batch size of 32.

Calibration aims to saturate CUDA compute, but cannot guarantee 100% GPU utilization: streaming/tokenization and transfers can still starve the GPU. Synthetic throughput is not end-to-end training throughput. The VRAM margin assumes other applications' memory use stays stable after calibration; it is not a runtime OOM recovery mechanism.

CUDA training defaults to expandable allocator segments to reduce fragmentation from variable-sized masked-token logits. Existing `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` settings are respected; restart training for allocator settings to take effect. Batch logits and loss references are released after backward and loss accumulation, before the next forward pass. CUDA logs include peak live tensor memory since the previous report (the first report includes setup); reserved memory includes cached blocks and is not the same as live tensor memory.

Training logs wall-clock tokens/sec and mean seconds/batch for each 100-batch interval, plus elapsed training time. These timings include streaming/tokenization, device transfers, and optimizer steps, with CUDA/MPS synchronization at reporting boundaries. The final summary reports overall averages; setup and checkpoint saving are excluded.

`test_mlm.py` runs 20 fixed MLM probes grouped into semantic, context-sensitivity, and lexical/syntactic sections. Each prints the top 20 tokens, logits, and full-vocabulary softmax probabilities. Supplied expected answers are ranked as leading-space tokens (ties share a rank); multi-token answers are reported without a single-token rank. The script only reads the checkpoint and does not grade predictions.

### Held-out MLM validation

Evaluate the saved checkpoint against a separate UTF-8 text file (one document per line):

```powershell
uv run --locked python validate_mlm.py --text-file .\data\heldout.txt
```

Or supply a Hugging Face dataset and an explicit held-out split:

```powershell
uv run --locked python validate_mlm.py --dataset Salesforce/wikitext --dataset-name wikitext-2-raw-v1 --split validation
```

The default is at most 100 batches of 8 sequences, seed 42, FP32 inference, and automatic CUDA/MPS/CPU selection. Options include `--checkpoint`, `--batch-size`, `--max-batches`, `--seed`, and `--device`. Checkpoints must match the current default `JebConfig` and tokenizer; `--tokenizer` must identify the tokenizer used during training.

Validation uses 15% target selection with the same 80/10/10 corruption as training and repeatable CPU masking. It reports cross-entropy averaged over prediction targets (not batches), top-1 accuracy over all selected targets, and accuracy restricted to inputs actually replaced by `[MASK]`. The last metric avoids the easy unchanged targets included in overall accuracy. The minimum-one-target fallback is retained for sequences containing maskable text. Repeatability assumes identical data, order, batch size, and software/hardware; it is not a cross-device bitwise guarantee.

Validation data must be excluded from training; the script cannot detect overlap. FineWeb training currently reserves no validation partition. A separate dataset such as WikiText measures out-of-domain performance, not a FineWeb holdout. Local lines are truncated to the model's 512-token limit, whereas streamed Hugging Face documents are packed into full-length sequences and an incomplete final chunk is discarded. Local text is loaded/tokenized in memory, so use a modest file or the streaming dataset option for large evaluations. The reported loss is an MLM reconstruction metric, not autoregressive perplexity.

### Model initialization and checkpoint compatibility

New Jeb models normalize the sum of token and position embeddings before the encoder. Embeddings, linear weights, and attention Q/K/V weights are independently initialized from a normal distribution with standard deviation 0.02; biases start at zero and LayerNorm scales at one. The MLM head and tied input/output embeddings are retained.

This conditioning change requires a fresh training run. Older checkpoints lack `embedding_norm` parameters and cannot be loaded directly by the updated model; do not bypass this with `strict=False`, since normalization changes the forward computation. Preserve older checkpoints separately before training: `train_mlm.py` still writes `jeb_mlm.pt` at completion. Improved semantic predictions must be verified after retraining, not assumed from the initialization change.

The older decision-head experiment can be run with:

```sh
uv run --locked python -m experimentation.train
uv run --locked python -m experimentation.stuff.store_bert
```

Those experiments require the local files under `data/`. Data and newly generated checkpoints are ignored by Git and must be copied separately to another PC. The already tracked checkpoint under `checkpoints/` remains tracked; `test_mlm.py` expects `jeb_mlm.pt`, not that archived checkpoint.

To update a dependency intentionally, use `uv add` and commit the resulting manifest and lockfile changes.
