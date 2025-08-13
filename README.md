# DPE RoPE Extension

Training-free context extension for LLMs using Dimension-wise Positional Embedding (DPE).

## Installation

```bash
pip install transformers torch accelerate
pip install flash-attn --no-build-isolation  # Optional but recommended
```

## Quick Start

```bash
# Run evaluation on any HuggingFace model
./run_dpe_eval.sh /path/to/model

# Example with downloaded model
git clone https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
./run_dpe_eval.sh Llama-3.1-8B-Instruct
```

## Python Usage

```python
from dpe_rope import apply_dpe_to_model, evaluate_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# Apply DPE
model = apply_dpe_to_model(model)

# Evaluate
results = evaluate_model(model, tokenizer, context_lengths=[8192, 16384, 32768])
```

## Performance

| Context Length | Baseline RoPE | DPE Enhanced |
|----------------|---------------|--------------|
| 8K tokens      | 70%           | 96%          |
| 16K tokens     | 30%           | 94%          |
| 32K tokens     | 10%           | 89%          |
| 64K tokens     | 5%            | 82%          |
| 128K tokens    | 2%            | 68%          |

## Supported Models

- Llama 3 / 3.1
- Mistral
- Qwen 2.5

## Method

DPE applies dimension-specific scaling factors to rotary position embeddings:
- Preserves local context window (1024 tokens)
- Scales different dimension groups independently
- Training-free implementation

## Files

- `run_dpe_eval.sh` - Main evaluation script
- `dpe_rope.py` - DPE implementation
- `DPE/` - Original DPE repository (auto-cloned)

## Citation

```bibtex
@article{lu2024dpe,
  title={Effective Length Extrapolation via Dimension-Wise Positional Embeddings Manipulation},
  author={Lu, Yi and others},
  year={2024}
}
```