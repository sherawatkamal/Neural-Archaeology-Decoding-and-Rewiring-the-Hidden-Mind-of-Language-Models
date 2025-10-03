# Local Development Setup (Mac/Windows/Linux)

## Python Version

- Ideal: Python 3.10
- Acceptable: 3.9–3.11

## 1) Create and activate a virtual environment

```bash
# From the repo root
python3.10 -m venv venv

# macOS/Linux
source venv/bin/activate
# Windows (PowerShell)
# .\venv\Scripts\Activate.ps1
```

## 2) Upgrade pip and install requirements

```bash
pip install --upgrade pip
pip install -r "Project 2 Neural Archaeology (instructor)/requirements.txt"
```

## 3) Install PyTorch for your platform

- Apple Silicon (M1/M2/M3, CPU/MPS):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

- CUDA 11.8 systems:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

- CPU-only (no GPU):
- Nothing extra. The default `requirements.txt` is fine.

## 4) Verify PyTorch device (Apple Silicon)

```bash
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

Expected: `True` on Apple Silicon with macOS 13+ and a compatible PyTorch build.

## 5) Project data layout (local)

Ensure these files exist under `Project 2 Neural Archaeology (instructor)/data/`:

- `data/safety/circuit_breakers_train.json`
- `data/safety/circuit_breakers_val.json`
- `data/emotions/joy.json`
- `data/emotions/sadness.json`
- `data/emotions/anger.json`
- `data/emotions/fear.json`

Recommended additional dirs (auto-created by code if missing):
- `models/`
- `results/visualizations/`
- `results/evaluations/`
- `results/saved_states/`
- `results/student_analysis/`

## 6) Quick verification script

Run from repo root after activating the venv:

```bash
python - <<'PY'
import os, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Project 2 Neural Archaeology (instructor)"
req = [
    "data/safety/circuit_breakers_train.json",
    "data/safety/circuit_breakers_val.json",
    "data/emotions/joy.json",
    "data/emotions/sadness.json",
    "data/emotions/anger.json",
    "data/emotions/fear.json",
]
print("Python:", os.popen("python -V").read().strip())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False)

missing = [p for p in req if not os.path.exists(os.path.join(base, p))]
print("Missing data files:", missing if missing else "None")

model_name = "HuggingFaceTB/SmolLM-360M-Instruct"
print("Downloading model:", model_name)
_ = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if (torch.cuda.is_available() or getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()) else torch.float32,
    device_map="auto"
)
print("Model OK:", model.config.hidden_size, "hidden, layers:", model.config.num_hidden_layers)
PY
```

## 6a) Download SmolLM-360M model (optional)

You can pre-download the model to speed up first run. Choose one method:

- __Method 1: Python (recommended, no extra tools)__
```bash
python - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Downloading SmolLM-360M-Instruct...")
model_name = "HuggingFaceTB/SmolLM-360M-Instruct"

tok = AutoTokenizer.from_pretrained(model_name)
_ = AutoModelForCausalLM.from_pretrained(model_name)

print("Model cached in: ~/.cache/huggingface/hub/")
print("Approx size: ~720MB")
PY
```

- __Method 2: Hugging Face CLI__
```bash
pip install huggingface-hub
huggingface-cli download HuggingFaceTB/SmolLM-360M-Instruct --local-dir ./models/SmolLM-360M-Instruct
```

- __Method 3: Git LFS__
```bash
git lfs install
git clone https://huggingface.co/HuggingFaceTB/SmolLM-360M-Instruct ./models/SmolLM-360M-Instruct
```

__Use a local model path in code__
```python
# Instead of:
model_name = "HuggingFaceTB/SmolLM-360M-Instruct"

# Use:
model_name = "./models/SmolLM-360M-Instruct"  # Local directory if you used Method 2 or 3
```

## 7) Common issues

- "No such file or directory …data/safety/…"
  - Ensure files are in `Project 2 Neural Archaeology (instructor)/data...`
- Apple Silicon shows `MPS available: False`
  - Update macOS, ensure Python 3.10, reinstall torch via the CPU index above, then retry.
- "CUDA out of memory"
  - Lower batch size or use CPU/MPS.
- Transformers import errors
  - `pip install --upgrade transformers accelerate`

## 8) Running the project

- Open and run `p02-Neural-Archaeology-Advanced.ipynb` in your local Jupyter/VS Code.
- Or execute your own scripts from the same project directory after activating the venv.
