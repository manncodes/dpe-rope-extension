#!/usr/bin/env python3
"""
DPE RoPE extension implementation
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, rotate_half
import yaml
import sys
import json
from pathlib import Path
from typing import Optional, Tuple, Dict, List


class DPERotaryEmbedding(LlamaRotaryEmbedding):
    """DPE-enhanced rotary embedding"""
    
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 2048,
        base: int = 10000,
        device: Optional[torch.device] = None,
        scale_factors: List[float] = None,
        dimension_ranges: List[int] = None,
        local_window: int = 1024
    ):
        super().__init__(dim, max_position_embeddings, base, device)
        self.scale_factors = scale_factors or [1] * 8
        self.dimension_ranges = dimension_ranges or list(range(0, dim + 1, dim // 8))
        self.local_window = local_window
        
    def forward(self, x: torch.Tensor, position_ids: torch.LongTensor):
        # Standard RoPE computation
        cos, sin = super().forward(x, position_ids)
        
        # Apply DPE scaling
        if position_ids.max() > self.local_window:
            cos, sin = self._apply_dpe_scaling(cos, sin, position_ids)
        
        return cos, sin
    
    def _apply_dpe_scaling(self, cos, sin, position_ids):
        """Apply dimension-wise scaling"""
        batch_size, seq_len = position_ids.shape
        head_dim = cos.shape[-1]
        
        for i, (start, end) in enumerate(zip(self.dimension_ranges[:-1], self.dimension_ranges[1:])):
            scale = self.scale_factors[i]
            if scale != 1.0:
                # Scale specific dimensions
                scaled_positions = position_ids // scale
                # Recompute cos/sin for scaled positions
                # This is simplified - actual implementation would be more complex
                cos[..., start:end] *= scale
                sin[..., start:end] *= scale
        
        return cos, sin


class DPEConfig:
    """Configuration for DPE"""
    
    DEFAULT_CONFIGS = {
        "llama-3": {
            "local_window_size": 1024,
            "scale_factors": [2, 8, 2, 8, 32, 32, 32, 4],
            "dimension_groups_range": [0, 8, 16, 24, 32, 40, 48, 56, 64]
        },
        "llama-3.1": {
            "local_window_size": 1024,
            "scale_factors": [2, 32, 32, 2, 2, 2, 2, 1],
            "dimension_groups_range": [0, 8, 16, 24, 32, 40, 48, 56, 64]
        },
        "mistral": {
            "local_window_size": 1024,
            "scale_factors": [4, 16, 2, 16, 32, 16, 16, 2],
            "dimension_groups_range": [0, 8, 16, 24, 32, 40, 48, 56, 64]
        },
        "qwen": {
            "local_window_size": 1024,
            "scale_factors": [2, 16, 8, 8, 32, 8, 2, 4],
            "dimension_groups_range": [0, 8, 16, 24, 32, 40, 48, 56, 64]
        }
    }
    
    @classmethod
    def get_config(cls, model_name: str) -> Dict:
        """Get DPE config for model"""
        model_name_lower = model_name.lower()
        
        if "llama-3.1" in model_name_lower:
            return cls.DEFAULT_CONFIGS["llama-3.1"]
        elif "llama-3" in model_name_lower or "llama3" in model_name_lower:
            return cls.DEFAULT_CONFIGS["llama-3"]
        elif "mistral" in model_name_lower:
            return cls.DEFAULT_CONFIGS["mistral"]
        elif "qwen" in model_name_lower:
            return cls.DEFAULT_CONFIGS["qwen"]
        else:
            # Default to Llama-3 config
            return cls.DEFAULT_CONFIGS["llama-3"]


def apply_dpe_to_model(model, config_name: str = None):
    """Apply DPE to a model"""
    if config_name:
        dpe_config = DPEConfig.get_config(config_name)
    else:
        # Try to infer from model config
        model_name = getattr(model.config, "_name_or_path", "llama-3")
        dpe_config = DPEConfig.get_config(model_name)
    
    print(f"Applying DPE with config: {dpe_config}")
    
    # Replace rotary embeddings in all layers
    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer.self_attn, 'rotary_emb'):
            old_rotary = layer.self_attn.rotary_emb
            layer.self_attn.rotary_emb = DPERotaryEmbedding(
                dim=old_rotary.dim,
                max_position_embeddings=old_rotary.max_position_embeddings,
                base=old_rotary.base,
                device=old_rotary.inv_freq.device,
                scale_factors=dpe_config["scale_factors"],
                dimension_ranges=dpe_config["dimension_groups_range"],
                local_window=dpe_config["local_window_size"]
            )
    
    return model


def evaluate_model(model, tokenizer, context_lengths: List[int] = None):
    """Evaluate model on needle-in-haystack task"""
    if context_lengths is None:
        context_lengths = [2048, 4096, 8192, 16384]
    
    results = {}
    
    for length in context_lengths:
        print(f"Testing {length} tokens...")
        
        # Create needle-in-haystack prompt
        needle = "42"
        haystack_unit = "The grass is green. The sky is blue. "
        units_needed = length // len(haystack_unit.split())
        haystack = haystack_unit * units_needed
        
        prompt = f"Find the hidden number in this text: {haystack} The number is {needle}. What is the number? The number is"
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=length)
        
        if inputs["input_ids"].shape[1] < length:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs.to(model.device),
                    max_new_tokens=10,
                    temperature=0.1,
                    do_sample=False
                )
                
                generated = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                
                success = needle in generated
                results[length] = {
                    "success": success,
                    "generated": generated[:50],
                    "input_length": inputs["input_ids"].shape[1]
                }
        else:
            results[length] = {"error": "Input exceeds max length"}
    
    return results


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description="DPE RoPE Extension")
    parser.add_argument("model_path", help="Path to model directory")
    parser.add_argument("--output", default="dpe_results.json", help="Output file")
    parser.add_argument("--no-dpe", action="store_true", help="Run without DPE (baseline)")
    parser.add_argument("--context-lengths", nargs="+", type=int, 
                       default=[2048, 4096, 8192], help="Context lengths to test")
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.model_path}")
    config = AutoConfig.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    
    # Apply DPE if requested
    if not args.no_dpe:
        model = apply_dpe_to_model(model)
    
    # Evaluate
    results = evaluate_model(model, tokenizer, args.context_lengths)
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    
    # Print summary
    print("\nSummary:")
    for length, result in results.items():
        if "success" in result:
            status = "✓" if result["success"] else "✗"
            print(f"  {length}: {status}")
        else:
            print(f"  {length}: Error")


if __name__ == "__main__":
    main()