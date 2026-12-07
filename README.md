# Jeb

**WE TINY AF™**

Jeb is an experimental language model and decision model, built from scratch with a focus on useful intelligence under extreme resource constraints.

## Mission

Build a small, self-contained model that can evaluate decisions rather than merely generate text.

Jeb's intended interface is:

`state + question + candidate option → score`

Given a state, a question, and an arbitrary candidate option, Jeb should assign that option a score reflecting how suitable it is. At inference time, callers can provide any number of candidates. Jeb scores them independently, and the caller selects the highest-scoring option or normalizes the scores into a probability distribution.

The goal is a compact decision-making model that can run locally, without depending on a remote API or a large language model at inference time.

### Long-term goals

- **Small:** Target roughly 200M parameters, with the possibility of staying smaller if experiments show that less is sufficient.
- **Memory-efficient:** Explore ternary weights (`-1`, `0`, `+1`), targeting a deployed footprint below 100 MB.
- **Generalizable:** Learn useful relationships and evaluate novel candidate options rather than memorize a fixed set of classes.
- **Self-contained:** Develop a native architecture and training pipeline rather than relying permanently on a large pretrained encoder.
- **Purpose-built:** Optimize for decision quality, not leaderboard performance on general-purpose language modeling.
- **Experimental:** Validate each architectural or training change against reproducible measurements.

These are goals, not claims about the current implementation. Jeb currently uses a small Transformer encoder trained with masked language modeling. Ternary weights, the final decision-scoring architecture, and the target deployment footprint remain future work.

### Design principles

1. **Measure before scaling.** More parameters and training tokens are useful only when they improve the capabilities we care about.
2. **Prefer controlled experiments.** Change one major variable at a time and compare against a fixed baseline.
3. **Separate language modeling from decision quality.** Lower masked-language-model loss does not automatically imply better decisions.
4. **Evaluate generalization.** Use held-out data and varied probes, including paraphrases, distractors, negation, and context-dependent choices.
5. **Keep the deployment budget in mind.** Architecture and training decisions should ultimately support a small, efficient inference model.
6. **Understand before optimizing.** Prefer experiments that explain why a change helps over unexplained gains from scaling.

### Current status

Jeb uses masked language modeling (MLM) to train a native Pre-RMSNorm + RoPE + SwiGLU Transformer encoder from scratch on the FineWeb `sample-10BT` dataset. The default architecture (`hidden_size=512`, `num_layers=10`, `num_heads=8`, `intermediate_size=1384`, factorized `embed_dim=256`) has about 32.0M trainable parameters excluding the shared token embedding/output weights and output bias, or 45.0M total with the 50,368-token ModernBERT vocabulary.

The project has explored different masking strategies and evaluated checkpoints using held-out MLM validation and fixed prediction probes. These experiments are intended to establish a baseline and identify the limitations of the current architecture and objective.

The current model is a research starting point, not yet the final decision model.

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

Training streams FineWeb from Hugging Face and saves `jeb_mlm.pt` in the repository root. On CUDA it uses BF16 autocast when supported, otherwise FP16 autocast with gradient scaling; model weights and checkpoints remain FP32. On M1/MPS, training uses BF16 autocast on macOS 14+ or FP16 with MPS gradient scaling on older macOS versions. CPU training stays FP32.

MPS masking runs on CPU to avoid its tensor-dependent GPU synchronization; gradients are cleared before the forward pass, and losses stay on-device until logging. Model weights and checkpoints remain FP32 on all devices.

The current default token budget is 500 million tokens, so this is a long-running job. Inference requires that checkpoint. First-time tokenizer/model downloads and streamed training require internet access.

Configure training with `--token-budget` (default: `500000000`, 500 million tokens) and `--batch-size` (default: `32` sequences per batch). Both accept positive integers. Batch size is manually configured on all devices; there is no automatic calibration or OOM recovery. Reduce it if training runs out of memory.

```sh
uv run --locked python train_mlm.py --token-budget 100000000 --batch-size 16
```

Use repeatable `--checkpoint-at TOKENS` options to save weight snapshots during a single run. Each `jeb_mlm_<TOKENS>.pt` is written after the first batch to reach the milestone, or at the final full-sequence token count if the stream rounds the budget down. Snapshots contain model weights only, not optimizer state. The final weights are still saved to `jeb_mlm.pt`.

```sh
uv run --locked python train_mlm.py --token-budget 5000000000 --checkpoint-at 500000000 --checkpoint-at 1000000000 --checkpoint-at 5000000000
```

CUDA training defaults to expandable allocator segments to reduce fragmentation from variable-sized masked-token logits. Existing `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` settings are respected; restart training for allocator settings to take effect. Batch logits and loss references are released after backward and loss accumulation, before the next forward pass.

CUDA logs include peak live tensor memory since the previous report (the first report includes setup); reserved memory includes cached blocks and is not the same as live tensor memory.

Training logs wall-clock tokens/sec and mean seconds/batch for each 100-batch interval, plus elapsed training time. These timings include streaming/tokenization, device transfers, and optimizer steps, with CUDA/MPS synchronization at reporting boundaries. The final summary reports overall averages; setup and checkpoint saving are excluded.

`test_mlm.py` runs 20 fixed MLM probes grouped into semantic, context-sensitivity, and lexical/syntactic sections. Each prints the top 20 tokens, logits, and full-vocabulary softmax probabilities. Supplied expected answers are ranked as leading-space tokens (ties share a rank); multi-token answers are reported without a single-token rank. The script only reads the checkpoint and does not grade predictions.

## Held-out MLM validation

Evaluate the saved checkpoint against a separate UTF-8 text file (one document per line):

```powershell
uv run --locked python validate_mlm.py --text-file .\data\heldout.txt
```

Or supply a Hugging Face dataset and an explicit held-out split:

```powershell
uv run --locked python validate_mlm.py --dataset Salesforce/wikitext --dataset-name wikitext-2-raw-v1 --split validation
```

The default is at most 100 batches of 8 sequences, seed 42, FP32 inference, and automatic CUDA/MPS/CPU selection. Options include `--checkpoint`, `--batch-size`, `--max-batches`, `--seed`, and `--device`. Checkpoints must match the current default `JebConfig` and tokenizer; `--tokenizer` must identify the tokenizer used during training.

Validation uses 15% target selection with the same 80/10/10 corruption as training and repeatable CPU masking. It reports cross-entropy averaged over prediction targets (not batches), top-1 accuracy over all selected targets, and accuracy restricted to inputs actually replaced by `[MASK]`. The last metric avoids the easy unchanged targets included in overall accuracy. The minimum-one-target fallback is retained for sequences containing maskable text.

Repeatability assumes identical data, order, batch size, and software/hardware; it is not a cross-device bitwise guarantee.

Validation data must be excluded from training; the script cannot detect overlap. FineWeb training currently reserves no validation partition. A separate dataset such as WikiText measures out-of-domain performance, not a FineWeb holdout.

Local lines are truncated to the model's 512-token limit, whereas streamed Hugging Face documents are packed into full-length sequences and an incomplete final chunk is discarded. Local text is loaded/tokenized in memory, so use a modest file or the streaming dataset option for large evaluations.

The reported loss is an MLM reconstruction metric, not autoregressive perplexity.

## Model initialization and checkpoint compatibility

New Jeb models normalize the sum of token and position embeddings before the encoder. Embeddings, linear weights, and attention Q/K/V weights are independently initialized from a normal distribution with standard deviation 0.02; biases start at zero and LayerNorm scales at one. The MLM head and tied input/output embeddings are retained.

This conditioning change requires a fresh training run. Older checkpoints lack `embedding_norm` parameters and cannot be loaded directly by the updated model; do not bypass this with `strict=False`, since normalization changes the forward computation.

The v2 encoder (Pre-RMSNorm, RoPE, SwiGLU, factorized 256-dim tied embeddings) replaces the earlier `nn.TransformerEncoder` architecture, so older checkpoints cannot load with the new defaults. Preserve older checkpoints separately before training: `train_mlm.py` still writes `jeb_mlm.pt` at completion. Improved semantic predictions must be verified after retraining.

## Decision-scoring fine-tuning

Jeb can be fine-tuned end-to-end as a `state + question + candidate -> score` cross-encoder on top of a pretrained v2 MLM checkpoint using `src/decision.py`, `src/decision_data.py`, `train_decision.py`, and `eval_decision.py`.

Supported Hugging Face datasets: `commonsense_qa`, `arc_easy`, `arc_challenge`, `openbookqa`, `sciq`, `hellaswag`, `race`, `winogrande`, and `boolq` (or local JSONL files via `--train-jsonl` / `--val-jsonl`). Key training flags include `--datasets`, `--val-datasets`, `--pooling (mean|marker)`, `--max-seq-len`, `--grad-accum`, `--label-smoothing`, `--dropout`, `--freeze-encoder`, and `--resume-decision`.

```sh
uv run --locked python train_decision.py --mlm-checkpoint checkpoints/runpod-v2-5b-20261207/jeb_mlm_5000000000.pt
uv run --locked python eval_decision.py --checkpoint jeb_decision.pt
```

Score ad-hoc candidates directly:

```sh
uv run --locked python eval_decision.py --checkpoint jeb_decision.pt --state "It is raining." --question "What should you bring?" --option "An umbrella" --option "Sunglasses"
```

### Current v2 baselines (reference)

- **v2 5B MLM encoder** (32.0M body / 45.0M total, 172 MB FP32): WikiText-2 validation MLM loss `2.4740`, all-target accuracy `56.22%`, `[MASK]`-only accuracy `51.82%`.
- **Decision fine-tuning baseline** (`jeb_decision.pt`, 4 epochs on `commonsense_qa` + `arc_easy` + `arc_challenge` + `openbookqa`, `mean` pooling): `36.80%` overall validation accuracy (MRR `0.5989`; OpenBookQA `52.00%`, ARC-Challenge `36.45%`, CommonsenseQA `32.68%`, ARC-Easy `32.46%`).

Note: `.pt` checkpoints are gitignored and must be copied separately when moving between machines.

## Previous decision-head experiments

The older decision-head experiment can be run with:

```sh
uv run --locked python -m experimentation.train
uv run --locked python -m experimentation.stuff.store_bert
```

Those experiments require the local files under `data/`. Data and newly generated checkpoints are ignored by Git and must be copied separately to another PC. The already tracked checkpoint under `checkpoints/` remains tracked; `test_mlm.py` expects `jeb_mlm.pt`, not that archived checkpoint.

## Development direction

The intended progression is:

1. Establish reproducible language-modeling and decision-evaluation baselines.
2. Investigate masking strategies, data quality, and model capacity through controlled experiments.
3. Develop and evaluate a candidate-scoring objective aligned with Jeb's mission.
4. Explore more efficient architectures and ternary-weight training or quantization.
5. Measure the actual inference footprint and decision quality before increasing model size.

Do not assume that a lower MLM loss, a larger model, or more training tokens automatically improves decision-making. The objective is to find the smallest model and training recipe that deliver useful, generalizable decisions.

To update a dependency intentionally, use `uv add` and commit the resulting manifest and lockfile changes.
