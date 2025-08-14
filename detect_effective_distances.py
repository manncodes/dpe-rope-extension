#!/usr/bin/env python3

import torch
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import numpy as np

sys.path.append("./DPE")

def detect_model_type(model_path):
    """Detect model architecture"""
    model_path_lower = str(model_path).lower()
    
    if "qwen" in model_path_lower:
        return "qwen"
    elif "mistral" in model_path_lower:
        return "mistral"
    else:
        return "llama"  # Default to llama

def run_detection_for_group(model, tokenizer, test_data, group_idx, scale_factors):
    """Run detection for a specific dimension group"""
    results = {}
    
    for scale in scale_factors:
        success_count = 0
        total_count = 0
        
        for test_case in test_data[:5]:  # Sample subset for speed
            prompt = test_case["prompt"] + "\nList all magic numbers:"
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, 
                             max_length=test_case["context_length"])
            
            if inputs["input_ids"].shape[1] < test_case["context_length"] * 0.9:
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs.to(model.device),
                        max_new_tokens=100,
                        temperature=0.1,
                        do_sample=False
                    )
                    
                    generated = tokenizer.decode(
                        outputs[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True
                    )
                    
                    for needle in test_case["needles"]:
                        total_count += 1
                        if needle in generated:
                            success_count += 1
        
        accuracy = success_count / total_count if total_count > 0 else 0
        results[scale] = accuracy
        print(f"  Group {group_idx}, Scale {scale}: {accuracy:.2%}")
    
    return results

def detect_effective_distances(model_path, output_dir):
    """Detect effective relative distances for all dimension groups"""
    
    # Load test data
    test_data_file = Path(output_dir) / "niah_test_data.json"
    with open(test_data_file, "r") as f:
        test_data = json.load(f)
    
    # Load model
    print(f"Loading model: {model_path}")
    config = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model_type = detect_model_type(model_path)
    
    # Import appropriate DPE module
    if model_type == "qwen":
        from dpe_for_qwen import replace_with_dpe
    elif model_type == "mistral":
        from dpe_for_mistral import replace_with_dpe
    else:
        from dpe_for_llama import replace_with_dpe
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    # Test different scale factors for each dimension group
    scale_factors_to_test = [1, 2, 4, 8, 16, 32, 64, 128]
    num_groups = 8
    detection_results = {}
    
    print("Detecting effective distances for each dimension group...")
    
    for group_idx in range(num_groups):
        print(f"\nTesting dimension group {group_idx + 1}/{num_groups}")
        
        # Create scale factors with current group varying
        best_scale = 1
        best_accuracy = 0
        
        for test_scale in scale_factors_to_test:
            # Apply DPE with test scale for this group
            scale_factors = [16] * num_groups  # Default scale
            scale_factors[group_idx] = test_scale
            
            # Apply configuration
            replace_with_dpe(
                scale_factors_arg=scale_factors,
                local_window_size_arg=1024,
                dim_groups_range_arg=list(range(0, 65, 8)),
                select_topk_dim_arg=False
            )
            
            # Test with subset of data
            group_results = run_detection_for_group(
                model, tokenizer, test_data[:10], group_idx, [test_scale]
            )
            
            if group_results[test_scale] > best_accuracy:
                best_accuracy = group_results[test_scale]
                best_scale = test_scale
        
        detection_results[f"group_{group_idx}"] = {
            "best_scale": best_scale,
            "accuracy": best_accuracy
        }
    
    # Extract optimal scale factors
    optimal_scales = [detection_results[f"group_{i}"]["best_scale"] for i in range(num_groups)]
    
    # Save detection results
    config_data = {
        "model": Path(model_path).name,
        "model_type": model_type,
        "local_window_size": 1024,
        "scale_factors": optimal_scales,
        "dimension_groups_range": list(range(0, 65, 8)),
        "detection_results": detection_results
    }
    
    output_file = Path(output_dir) / "detection_results.json"
    with open(output_file, "w") as f:
        json.dump(config_data, f, indent=2)
    
    print(f"\nOptimal scale factors: {optimal_scales}")
    print(f"Results saved to {output_file}")
    
    return optimal_scales

if __name__ == "__main__":
    model_path = sys.argv[1]
    output_dir = sys.argv[2]
    detect_effective_distances(model_path, output_dir)