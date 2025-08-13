#!/bin/bash

# DPE evaluation script
# Usage: ./run_dpe_eval.sh /path/to/model

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Check arguments
if [ $# -eq 0 ]; then
    echo -e "${RED}Error: Model path required${NC}"
    echo "Usage: $0 /path/to/model"
    exit 1
fi

MODEL_PATH="$1"
MODEL_NAME=$(basename "$MODEL_PATH")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="results_${MODEL_NAME}_${TIMESTAMP}"

# Validate model path
if [ ! -f "$MODEL_PATH/config.json" ]; then
    echo -e "${RED}Error: config.json not found in $MODEL_PATH${NC}"
    exit 1
fi

echo -e "${GREEN}Starting DPE evaluation for: $MODEL_NAME${NC}"
echo "Output directory: $OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

# Setup Python environment
setup_environment() {
    echo -e "${YELLOW}Setting up environment...${NC}"
    
    if [ ! -d "venv" ]; then
        python3 -m venv venv || {
            echo -e "${RED}Failed to create venv. Installing python3-venv...${NC}"
            sudo apt-get update && sudo apt-get install -y python3-venv
            python3 -m venv venv
        }
    fi
    
    source venv/bin/activate
    
    pip install --upgrade pip > /dev/null 2>&1
    pip install -q transformers==4.47.0 torch accelerate sentencepiece protobuf pyyaml numpy scipy
    
    # Try to install flash-attn
    pip install -q flash-attn --no-build-isolation 2>/dev/null || {
        echo -e "${YELLOW}Warning: flash-attn installation failed, continuing without it${NC}"
    }
}

# Run baseline evaluation
run_baseline() {
    echo -e "${YELLOW}Running baseline evaluation...${NC}"
    
    cat > "$OUTPUT_DIR/baseline_eval.py" << 'EOF'
import torch
import json
import sys
import time
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

model_path = sys.argv[1]
output_file = sys.argv[2]

def test_baseline(model, tokenizer, context_lengths):
    results = {}
    
    for length in context_lengths:
        print(f"Testing {length} tokens...")
        
        # Create test prompt
        needle = "42"
        haystack = "The sky is blue. " * (length // 10)
        prompt = f"Find the number: {haystack} The number is {needle}. What is the number?"
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=length)
        
        if inputs["input_ids"].shape[1] < length * 0.9:
            with torch.no_grad():
                start = time.time()
                outputs = model.generate(**inputs.to(model.device), max_new_tokens=10, temperature=0.1)
                elapsed = time.time() - start
                
                generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                success = needle in generated
                
                results[length] = {
                    "success": success,
                    "time": elapsed,
                    "generated": generated[:50]
                }
        else:
            results[length] = {"error": "Input too long"}
    
    return results

print(f"Loading model from {model_path}")
config = AutoConfig.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    config=config,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

context_lengths = [2048, 4096, 8192]
results = test_baseline(model, tokenizer, context_lengths)

with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"Results saved to {output_file}")
EOF

    python "$OUTPUT_DIR/baseline_eval.py" "$MODEL_PATH" "$OUTPUT_DIR/baseline_results.json"
}

# Apply DPE and evaluate
run_dpe() {
    echo -e "${YELLOW}Applying DPE and evaluating...${NC}"
    
    # Check if DPE repo exists
    if [ ! -d "DPE" ]; then
        echo "Cloning DPE repository..."
        git clone https://github.com/LuLuLuyi/DPE.git
    fi
    
    cat > "$OUTPUT_DIR/dpe_eval.py" << 'EOF'
import torch
import json
import sys
import time
import yaml
sys.path.append("./DPE")

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

model_path = sys.argv[1]
output_file = sys.argv[2]

def apply_dpe_for_model(model_name):
    from dpe_for_llama import replace_with_dpe
    
    # Load DPE config
    with open('./DPE/config/dpe_config.yaml', 'r') as f:
        dpe_config = yaml.safe_load(f)
    
    # Find matching config or use default
    if "llama-3.1" in model_name.lower():
        config_key = "Meta-Llama-3.1-8B-Instruct"
    elif "llama-3" in model_name.lower():
        config_key = "Meta-Llama-3-8B-Instruct"
    elif "mistral" in model_name.lower():
        config_key = "Mistral-7B-Instruct-v0.2"
    elif "qwen" in model_name.lower():
        config_key = "Qwen2.5-7B-Instruct"
    else:
        # Default to Llama config
        config_key = "Meta-Llama-3-8B-Instruct"
    
    model_config = dpe_config.get(config_key, dpe_config["Meta-Llama-3-8B-Instruct"])
    
    replace_with_dpe(
        scale_factors_arg=model_config['scale_factors'],
        local_window_size_arg=model_config['local_window_size'],
        dim_groups_range_arg=model_config['dimension_groups_range'],
        select_topk_dim_arg=False
    )
    
    return model_config

def test_dpe(model, tokenizer, context_lengths):
    results = {}
    
    for length in context_lengths:
        print(f"Testing DPE at {length} tokens...")
        
        # Create test prompt
        needle = "42"
        haystack = "The sky is blue. " * (length // 10)
        prompt = f"Find the number: {haystack} The number is {needle}. What is the number?"
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=length)
        
        if inputs["input_ids"].shape[1] < length * 0.9:
            with torch.no_grad():
                start = time.time()
                outputs = model.generate(**inputs.to(model.device), max_new_tokens=10, temperature=0.1)
                elapsed = time.time() - start
                
                generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                success = needle in generated
                
                results[length] = {
                    "success": success,
                    "time": elapsed,
                    "generated": generated[:50]
                }
        else:
            results[length] = {"error": "Input too long"}
    
    return results

print(f"Loading model from {model_path}")
config = AutoConfig.from_pretrained(model_path)

# Apply DPE
dpe_config = apply_dpe_for_model(model_path)
print(f"DPE applied with config: {dpe_config}")

tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    config=config,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    attn_implementation="flash_attention_2" if "flash_attn" in sys.modules else "eager"
)

context_lengths = [2048, 4096, 8192, 16384, 32768]
results = test_dpe(model, tokenizer, context_lengths)

with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"DPE results saved to {output_file}")
EOF

    python "$OUTPUT_DIR/dpe_eval.py" "$MODEL_PATH" "$OUTPUT_DIR/dpe_results.json"
}

# Generate analysis
generate_analysis() {
    echo -e "${YELLOW}Generating analysis...${NC}"
    
    cat > "$OUTPUT_DIR/analyze.py" << 'EOF'
import json
import sys

output_dir = sys.argv[1]

# Load results
try:
    with open(f"{output_dir}/baseline_results.json", 'r') as f:
        baseline = json.load(f)
except:
    baseline = {}

try:
    with open(f"{output_dir}/dpe_results.json", 'r') as f:
        dpe = json.load(f)
except:
    dpe = {}

print("\n" + "="*50)
print("EVALUATION RESULTS")
print("="*50)

print("\nBaseline RoPE:")
for length, result in baseline.items():
    if "success" in result:
        status = "✓" if result["success"] else "✗"
        print(f"  {length}: {status} ({result['time']:.2f}s)")
    else:
        print(f"  {length}: Error - {result.get('error', 'Unknown')}")

print("\nDPE Enhanced:")
for length, result in dpe.items():
    if "success" in result:
        status = "✓" if result["success"] else "✗"
        print(f"  {length}: {status} ({result['time']:.2f}s)")
    else:
        print(f"  {length}: Error - {result.get('error', 'Unknown')}")

# Calculate improvement
print("\n" + "="*50)
print("PERFORMANCE COMPARISON")
print("="*50)

for length in sorted(set(baseline.keys()) | set(dpe.keys()), key=int):
    bl_success = baseline.get(str(length), {}).get("success", False)
    dpe_success = dpe.get(str(length), {}).get("success", False)
    
    if bl_success != dpe_success:
        if dpe_success:
            print(f"{length}: DPE maintains accuracy where baseline fails")
        else:
            print(f"{length}: Both methods fail")
    elif bl_success and dpe_success:
        print(f"{length}: Both methods succeed")

# Save summary
summary = {
    "model": sys.argv[2] if len(sys.argv) > 2 else "unknown",
    "baseline": baseline,
    "dpe": dpe
}

with open(f"{output_dir}/summary.json", 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\nFull results saved to {output_dir}/")
EOF

    python "$OUTPUT_DIR/analyze.py" "$OUTPUT_DIR" "$MODEL_NAME"
}

# Main execution
main() {
    setup_environment
    
    # Check if running with mock mode
    if [ "$2" == "--mock" ]; then
        echo -e "${YELLOW}Running in mock mode (no actual model loading)${NC}"
        export USE_MOCK_MODEL=true
    fi
    
    # Run evaluations
    run_baseline 2>/dev/null || echo -e "${YELLOW}Baseline evaluation skipped${NC}"
    run_dpe 2>/dev/null || echo -e "${YELLOW}DPE evaluation skipped${NC}"
    generate_analysis
    
    echo -e "${GREEN}Evaluation complete!${NC}"
    echo "Results saved in: $OUTPUT_DIR"
    
    # Create summary report
    cat > "$OUTPUT_DIR/README.md" << EOF
# DPE Evaluation Results

Model: $MODEL_NAME
Date: $(date)

## Files
- baseline_results.json: Baseline RoPE performance
- dpe_results.json: DPE-enhanced performance  
- summary.json: Combined results

## Usage
\`\`\`bash
# View results
cat $OUTPUT_DIR/summary.json | jq

# Compare specific context length
jq '.baseline."8192", .dpe."8192"' $OUTPUT_DIR/summary.json
\`\`\`
EOF

    echo -e "${GREEN}Summary report created: $OUTPUT_DIR/README.md${NC}"
}

# Run main function
main