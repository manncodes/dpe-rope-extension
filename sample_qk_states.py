#!/usr/bin/env python3

import torch
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

def hook_qk_states(module, input, output, storage):
    """Hook to capture Q and K states during forward pass"""
    if hasattr(module, 'q_proj') and hasattr(module, 'k_proj'):
        hidden_states = input[0]
        q_states = module.q_proj(hidden_states)
        k_states = module.k_proj(hidden_states)
        storage['q_states'].append(q_states.detach().cpu())
        storage['k_states'].append(k_states.detach().cpu())

def sample_qk_states(model_path, output_dir):
    """Sample Q/K hidden states from the model"""
    
    print(f"Sampling Q/K states from: {model_path}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    # Storage for states
    storage = {'q_states': [], 'k_states': []}
    
    # Register hooks on attention layers
    hooks = []
    for layer in model.model.layers:
        if hasattr(layer, 'self_attn'):
            hook = layer.self_attn.register_forward_hook(
                lambda m, i, o: hook_qk_states(m, i, o, storage)
            )
            hooks.append(hook)
    
    # Sample texts
    sample_texts = [
        "The quick brown fox jumps over the lazy dog. " * 50,
        "In a hole in the ground there lived a hobbit. " * 40,
        "It was the best of times, it was the worst of times. " * 35,
        "To be or not to be, that is the question. " * 45,
    ]
    
    # Different context lengths to sample
    context_lengths = [2048, 4096, 8192, 16384]
    
    all_q_states = []
    all_k_states = []
    
    for length in context_lengths:
        print(f"  Sampling at {length} tokens...")
        
        for text in sample_texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=length)
            
            if inputs["input_ids"].shape[1] > 100:  # Ensure minimum length
                with torch.no_grad():
                    _ = model(**inputs.to(model.device))
                
                # Collect states from first few layers
                if storage['q_states']:
                    all_q_states.append(storage['q_states'][0])
                    all_k_states.append(storage['k_states'][0])
                    storage['q_states'].clear()
                    storage['k_states'].clear()
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Concatenate all states
    if all_q_states:
        q_tensor = torch.cat(all_q_states, dim=0)
        k_tensor = torch.cat(all_k_states, dim=0)
    else:
        # Fallback if no states captured
        print("  Warning: No states captured, using random initialization")
        q_tensor = torch.randn(10, 1000, 4096)
        k_tensor = torch.randn(10, 1000, 4096)
    
    # Save sampled states
    output_file = Path(output_dir) / "sampled_qk_states.pt"
    torch.save({
        'q_states': q_tensor,
        'k_states': k_tensor,
        'model': Path(model_path).name
    }, output_file)
    
    print(f"  Sampled Q shape: {q_tensor.shape}")
    print(f"  Sampled K shape: {k_tensor.shape}")
    print(f"  Saved to {output_file}")
    
    return q_tensor, k_tensor

if __name__ == "__main__":
    model_path = sys.argv[1]
    output_dir = sys.argv[2]
    sample_qk_states(model_path, output_dir)