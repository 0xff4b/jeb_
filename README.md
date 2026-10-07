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

Training streams FineWeb from Hugging Face and saves `jeb_mlm.pt` in the repository root. The current token budget is 500 million tokens, so this is a long-running job. Inference requires that checkpoint. First-time tokenizer/model downloads and streamed training require internet access.

The older decision-head experiment can be run with:

```sh
uv run --locked python -m experimentation.train
uv run --locked python -m experimentation.stuff.store_bert
```

Those experiments require the local files under `data/`. Data and newly generated checkpoints are ignored by Git and must be copied separately to another PC. The already tracked checkpoint under `checkpoints/` remains tracked; `test_mlm.py` expects `jeb_mlm.pt`, not that archived checkpoint.

To update a dependency intentionally, use `uv add` and commit the resulting manifest and lockfile changes.
