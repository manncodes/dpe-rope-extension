# DPE Auto - Automatic RoPE Extension

One-command DPE (Dimension-wise Positional Embedding) configuration for any transformer model.

## Installation

```bash
git clone https://github.com/manncodes/dpe-rope-extension
cd dpe-rope-extension
pip install -r requirements.txt
```

## Quick Start

```bash
# Just pass the model path - handles everything automatically
./auto_dpe.sh Qwen/Qwen2.5-0.5B-Instruct

# Local model
./auto_dpe.sh /path/to/your/model

# Downloaded HuggingFace model
git lfs clone https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
./auto_dpe.sh ./Llama-3.2-1B-Instruct
```

The script automatically:
1. Detects optimal scale factors for each dimension group
2. Identifies key dimensions via attention contribution
3. Creates DPE configuration
4. Evaluates baseline vs DPE performance
5. Generates complete report

## Output

```
dpe_auto_<model>_<timestamp>/
├── detection_results.json     # Detected scale factors
├── qk_2_norm_selected_dim.pt  # Key dimensions
├── dpe_config.yaml            # Final configuration
├── baseline_results.json      # Baseline evaluation
├── dpe_results.json           # DPE evaluation
└── report.txt                 # Summary report
```

## Using Generated Config

```python
import yaml
from transformers import AutoModelForCausalLM
sys.path.append("./DPE")
from dpe_for_llama import replace_with_dpe

# Load auto-generated config
with open('dpe_auto_model_timestamp/dpe_config.yaml') as f:
    config = yaml.safe_load(f)

model_config = config['your-model-name']

# Apply DPE
replace_with_dpe(
    scale_factors_arg=model_config['scale_factors'],
    local_window_size_arg=model_config['local_window_size'],
    dim_groups_range_arg=model_config['dimension_groups_range'],
    select_topk_dim_arg=False
)

# Load model with DPE
model = AutoModelForCausalLM.from_pretrained(
    "your-model",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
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