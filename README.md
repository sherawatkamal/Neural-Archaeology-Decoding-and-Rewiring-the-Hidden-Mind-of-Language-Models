# Neural Archaeology: Decoding and Rewiring Language Model Representations

Note: You can run this project either on Google Colab or locally. For a minimal local setup guide, see [LOCAL_DEVELOPMENT.md](./LOCAL_DEVELOPMENT.md).

## Detailed Google Colab Setup Instructions

### Step 1: Initial Setup & Data Preparation

**CRITICAL: Data Setup Options**

__Option A: Automatic Setup (Recommended)__
```bash
# Run this in the first cell - it handles everything
!git clone https://github.com/jinming99/learn-ml-by-building.git
!cd learn-ml-by-building/Project\ 2\ Neural\ Archaeology && ls -la data/
```

__Option B: Manual Data Upload (If GitHub is unavailable)__

Create this exact structure in Colab:
```
/content/
├── data/
│   ├── safety/
│   │   ├── circuit_breakers_train.json  (required)
│   │   └── circuit_breakers_val.json    (required)
│   └── emotions/
│       ├── joy.json      (required)
│       ├── sadness.json  (required)
│       ├── anger.json    (required)
│       └── fear.json     (required)
├── models/               (for saved checkpoints)
└── results/
    ├── visualizations/   (for plots)
    ├── evaluations/      (for metrics)
    ├── saved_states/     (for artifacts)
    └── student_analysis/ (YOUR WORK GOES HERE)
```

Upload files to Colab:
```python
from google.colab import files
import os

os.makedirs('/content/data/safety', exist_ok=True)
os.makedirs('/content/data/emotions', exist_ok=True)

# Upload each file when prompted
uploaded = files.upload()

# Save to correct location
for filename, content in uploaded.items():
    if 'circuit' in filename:
        path = f'/content/data/safety/{filename}'
    else:
        path = f'/content/data/emotions/{filename}'
    with open(path, 'wb') as f:
        f.write(content)
print('✅ Files saved')
```

### Step 2: Essential Runtime & Model Setup

__Enable GPU for 10x faster processing__
1. Runtime > Change runtime type
2. Hardware accelerator: GPU (T4 or better)
3. Save (runtime restarts)

__Verify GPU and Download Model__
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("GPU Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Downloading SmolLM-360M-Instruct model...")
model_name = "HuggingFaceTB/SmolLM-360M-Instruct"

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    print("✓ Model downloaded successfully")
    print(f"  Model size: {model.num_parameters()/1e6:.1f}M parameters")
    print(f"  Hidden dim: {model.config.hidden_size}")
    print(f"  Layers: {model.config.num_hidden_layers}")

    # Quick inference test
    test = tokenizer("Hello", return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**test, max_length=10)
    print("✓ Inference OK:", tokenizer.decode(out[0]))

except Exception as e:
    print(f"✗ Model download failed: {e}")
    print("Try: Runtime > Restart runtime, then re-run")
```

### Optional: Download SmolLM-360M model in advance

If you prefer to pre-download the model (useful to avoid repeated downloads), choose one method:

- __Method 1: Python (no extra tools)__
  ```python
  from transformers import AutoModelForCausalLM, AutoTokenizer
  
  print("Downloading SmolLM-360M-Instruct...")
  model_name = "HuggingFaceTB/SmolLM-360M-Instruct"
  
  _ = AutoTokenizer.from_pretrained(model_name)
  _ = AutoModelForCausalLM.from_pretrained(model_name)
  
  print("Model cached in: ~/.cache/huggingface/hub/")
  print("Approx size: ~720MB")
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

__Use a local model path (if you downloaded to a directory)__
```python
# Instead of:
model_name = "HuggingFaceTB/SmolLM-360M-Instruct"

# Use:
model_name = "./models/SmolLM-360M-Instruct"  # Local directory if you used Method 2 or 3
```

### Step 3: Verify Complete Setup

Run this verification cell before starting the assignment:
```python
import os
import torch

def verify_setup():
    """Comprehensive setup verification"""
    checks = []

    # 1) GPU check
    checks.append(f"GPU: {'OK' if torch.cuda.is_available() else 'MISSING'}")
    if torch.cuda.is_available():
        checks.append(f"GPU Name: {torch.cuda.get_device_name(0)}")

    # 2) Data files
    required_files = {
        'data/safety/circuit_breakers_train.json': 'Safety training data',
        'data/safety/circuit_breakers_val.json': 'Safety validation data',
        'data/emotions/joy.json': 'Joy scenarios',
        'data/emotions/sadness.json': 'Sadness scenarios',
        'data/emotions/anger.json': 'Anger scenarios',
        'data/emotions/fear.json': 'Fear scenarios'
    }
    for path, desc in required_files.items():
        checks.append(f"{desc}: {'FOUND' if os.path.exists(path) else 'MISSING'} ({path})")

    # 3) Directories
    dirs = ['models', 'results/visualizations', 'results/evaluations', 
            'results/saved_states', 'results/student_analysis']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        checks.append(f"Dir ready: {d}")

    # 4) Package versions
    import transformers, sklearn
    checks.append(f"Transformers: {transformers.__version__}")
    checks.append(f"Scikit-learn: {sklearn.__version__}")
    checks.append(f"PyTorch: {torch.__version__}")

    print("SETUP VERIFICATION\n" + "="*50)
    for c in checks:
        print("-", c)

verify_setup()
```

### Step 4: Expected File Structure

After setup, your Colab environment should have:
```
/content/
├── learn-ml-by-building/           # Cloned repo (if using Option A)
│   └── Project 2 Neural Archaeology/
│       └── data/                   # Original data location
├── data/                           # Working data directory
│   ├── safety/
│   │   ├── circuit_breakers_train.json  (~2.5MB)
│   │   └── circuit_breakers_val.json    (~500KB)
│   └── emotions/
│       ├── joy.json      (~100KB)
│       ├── sadness.json  (~100KB)
│       ├── anger.json    (~100KB)
│       └── fear.json     (~100KB)
├── models/                         # Your saved models
├── results/
│   ├── visualizations/            # Generated plots
│   ├── evaluations/               # Metrics/scores
│   ├── saved_states/              # Pickled objects
│   └── student_analysis/          # YOUR ANSWERS
└── neural_archaeology.ipynb        # This notebook
```

### Step 5: Memory & Runtime Management

__Monitor Resources__
```bash
!nvidia-smi  # GPU memory
```
```python
import psutil
print(f"RAM: {psutil.virtual_memory().percent}% used")
```
```bash
!df -h /content  # Disk space
```

__If you run out of memory__
```python
import gc, torch
gc.collect(); torch.cuda.empty_cache()
```
Last resort: Runtime > Restart runtime (then rerun setup cells)

### Common Setup Issues

- **"No such file or directory: data/safety/..."** — Data not prepared. Re-run Step 1.
- **"CUDA out of memory"** — Reduce batch_size to 4 or 8.
- **"Model download interrupted"** — Runtime > Restart runtime, then retry.
- **"Can't import transformers"** — `!pip install transformers accelerate`
- **Files disappear after restart** — Normal for Colab; re-run setup cells.

### Quick Test After Setup

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, json, os

model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-360M-Instruct")
print(f"✓ Model loaded: {model.config.num_hidden_layers} layers")

with open('data/safety/circuit_breakers_train.json', 'r') as f:
    data = json.load(f)
print(f"✓ Safety data: {len(data)} examples")

with open('data/emotions/joy.json', 'r') as f:
    joy = json.load(f)
print(f"✓ Emotion data: {len(joy)} joy examples")

print("\n🎉 Setup complete! Proceed to Section 0")
```

## References

- **Representation Engineering** - [Zou et al., 2023](https://arxiv.org/abs/2310.01405)
- **Circuit Breaker** - [Zou et al., 2024](https://www.circuit-breaker.ai/)
- **Backtracking for Safety** - [Zhang et al., 2024](https://arxiv.org/abs/2409.14586), [Sel et al., 2025](https://arxiv.org/abs/2503.08919)

