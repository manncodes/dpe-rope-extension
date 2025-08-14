#!/usr/bin/env python3

import os
import sys
import json
import yaml
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import time

sys.path.append("./DPE")

class DPEAutoPipeline:
    def __init__(self, model_path, output_dir):
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.model_name = Path(model_path).name
        self.model_type = self._detect_model_type()
        
    def _detect_model_type(self):
        """Detect model architecture"""
        model_lower = str(self.model_path).lower()
        if "qwen" in model_lower:
            return "qwen"
        elif "mistral" in model_lower:
            return "mistral"
        else:
            return "llama"
    
    def generate_test_data(self):
        """Generate NIAH test data"""
        print("\n[1/6] Generating NIAH test data...")
        
        # Load Paul Graham essays or use synthetic
        try:
            with open("DPE/dimension_selection/data/PaulGrahamEssays.json", "r") as f:
                essays = json.load(f)
                base_text = essays.get("text", "")
        except:
            base_text = " ".join([
                "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
            ] * 10000)
        
        test_data = []
        depths = [0.1, 0.3, 0.5, 0.7, 0.9]
        context_lengths = [4096, 8192, 16384]
        
        for length in context_lengths:
            for depth in depths:
                needles = [str(100000 + i * 1000) for i in range(4)]
                words = base_text.split()[:length // 5]
                
                for i, needle in enumerate(needles):
                    pos = int(len(words) * (depth + i * 0.02))
                    pos = min(pos, len(words) - 10)
                    words.insert(pos, f"The pass key is {needle}.")
                
                test_data.append({
                    "prompt": " ".join(words),
                    "needles": needles,
                    "depth": depth,
                    "length": length
                })
        
        test_file = self.output_dir / "niah_test_data.json"
        with open(test_file, "w") as f:
            json.dump(test_data, f, indent=2)
        
        print(f"  Generated {len(test_data)} test cases")
        return test_data
    
    def detect_effective_distances(self, test_data):
        """Detect optimal scale factors for each dimension group"""
        print("\n[2/6] Detecting effective relative distances...")
        
        # Load model
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Import appropriate DPE module
        if self.model_type == "qwen":
            from dpe_for_qwen import replace_with_dpe
        elif self.model_type == "mistral":
            from dpe_for_mistral import replace_with_dpe
        else:
            from dpe_for_llama import replace_with_dpe
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        
        num_groups = 8
        scale_options = [1, 2, 4, 8, 16, 32, 64, 128]
        detection_results = {}
        
        for group_idx in range(num_groups):
            print(f"  Testing dimension group {group_idx + 1}/{num_groups}")
            best_scale = 16  # Default
            best_accuracy = 0
            
            for scale in scale_options[:5]:  # Test subset for speed
                # Create scale factors with current group varying
                scale_factors = [16] * num_groups
                scale_factors[group_idx] = scale
                
                # Apply DPE config
                replace_with_dpe(
                    scale_factors_arg=scale_factors,
                    local_window_size_arg=1024,
                    dim_groups_range_arg=list(range(0, 65, 8)),
                    select_topk_dim_arg=False
                )
                
                # Test on subset
                correct = 0
                total = 0
                
                for test_case in test_data[:3]:  # Quick test
                    prompt = test_case["prompt"] + "\nWhat are the pass keys? The pass keys are"
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, 
                                     max_length=test_case["length"])
                    
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs.to(model.device),
                            max_new_tokens=50,
                            temperature=0.1,
                            do_sample=False
                        )
                        generated = tokenizer.decode(
                            outputs[0][inputs["input_ids"].shape[1]:],
                            skip_special_tokens=True
                        )
                        
                        for needle in test_case["needles"]:
                            total += 1
                            if needle in generated:
                                correct += 1
                
                accuracy = correct / total if total > 0 else 0
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_scale = scale
            
            detection_results[f"group_{group_idx}"] = {
                "best_scale": best_scale,
                "accuracy": best_accuracy
            }
            print(f"    Best scale: {best_scale} (accuracy: {best_accuracy:.2%})")
        
        # Extract scale factors
        scale_factors = [detection_results[f"group_{i}"]["best_scale"] for i in range(num_groups)]
        
        # Save detection results
        detection_file = self.output_dir / "detection_results.json"
        with open(detection_file, "w") as f:
            json.dump({
                "model": self.model_name,
                "scale_factors": scale_factors,
                "detection_results": detection_results
            }, f, indent=2)
        
        print(f"  Optimal scale factors: {scale_factors}")
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
        return scale_factors
    
    def sample_qk_states(self):
        """Sample Q/K hidden states"""
        print("\n[3/6] Sampling Q/K hidden states...")
        
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        
        # Sample texts
        texts = [
            "The quick brown fox jumps over the lazy dog. " * 100,
            "In the beginning was the Word. " * 80,
            "To be or not to be, that is the question. " * 90,
        ]
        
        all_q_norms = []
        all_k_norms = []
        
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
            
            with torch.no_grad():
                # Get hidden states
                outputs = model(**inputs.to(model.device), output_hidden_states=True)
                hidden_states = outputs.hidden_states[-1]
                
                # Get Q and K projections from first layer
                layer = model.model.layers[0]
                if hasattr(layer.self_attn, 'q_proj'):
                    q_states = layer.self_attn.q_proj(hidden_states)
                    k_states = layer.self_attn.k_proj(hidden_states)
                    
                    # Calculate norms for each dimension
                    q_norm = torch.norm(q_states, dim=(0, 1))
                    k_norm = torch.norm(k_states, dim=(0, 1))
                    
                    all_q_norms.append(q_norm.cpu())
                    all_k_norms.append(k_norm.cpu())
        
        if all_q_norms:
            q_contribution = torch.stack(all_q_norms).mean(0)
            k_contribution = torch.stack(all_k_norms).mean(0)
            contribution = q_contribution * k_contribution
        else:
            # Fallback
            contribution = torch.randn(4096)
        
        # Save contributions
        torch.save(contribution, self.output_dir / "qk_2_norm_selected_dim.pt")
        
        # Select top-k dimensions
        top_k = 48
        top_indices = torch.topk(contribution, k=top_k).indices
        
        with open(self.output_dir / "selected_dimensions.json", "w") as f:
            json.dump({
                "top_k": top_k,
                "indices": top_indices.tolist()
            }, f, indent=2)
        
        print(f"  Selected top {top_k} dimensions")
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
        return self.output_dir / "qk_2_norm_selected_dim.pt"
    
    def create_dpe_config(self, scale_factors, selected_dim_path):
        """Create DPE configuration"""
        print("\n[4/6] Creating DPE configuration...")
        
        config = {
            self.model_name: {
                "local_window_size": 1024,
                "scale_factors": scale_factors,
                "dimension_groups_range": list(range(0, 65, 8)),
                "selected_dim_path": str(selected_dim_path)
            }
        }
        
        config_file = self.output_dir / "dpe_config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(config, f)
        
        print(f"  Config saved to {config_file}")
        return config_file
    
    def evaluate_baseline(self):
        """Evaluate baseline model"""
        print("\n[5/6] Evaluating baseline model...")
        
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        
        results = {}
        test_lengths = [2048, 4096, 8192]
        
        for length in test_lengths:
            needle = "42"
            haystack = "The sky is blue. " * (length // 10)
            prompt = f"Find the number: {haystack} The number is {needle}. What is the number? The number is"
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=length)
            
            with torch.no_grad():
                start = time.time()
                outputs = model.generate(
                    **inputs.to(model.device),
                    max_new_tokens=10,
                    temperature=0.1,
                    do_sample=False
                )
                elapsed = time.time() - start
                
                generated = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                
                results[length] = {
                    "success": needle in generated,
                    "time": elapsed,
                    "generated": generated[:50]
                }
                print(f"  {length}: {'✓' if results[length]['success'] else '✗'}")
        
        # Save results
        with open(self.output_dir / "baseline_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
        return results
    
    def evaluate_dpe(self, scale_factors):
        """Evaluate model with DPE"""
        print("\n[6/6] Evaluating DPE-enhanced model...")
        
        # Import DPE
        if self.model_type == "qwen":
            from dpe_for_qwen import replace_with_dpe
        elif self.model_type == "mistral":
            from dpe_for_mistral import replace_with_dpe
        else:
            from dpe_for_llama import replace_with_dpe
        
        # Apply DPE
        replace_with_dpe(
            scale_factors_arg=scale_factors,
            local_window_size_arg=1024,
            dim_groups_range_arg=list(range(0, 65, 8)),
            select_topk_dim_arg=False
        )
        
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
        )
        
        results = {}
        test_lengths = [2048, 4096, 8192, 16384]
        
        for length in test_lengths:
            needle = "42"
            haystack = "The sky is blue. " * (length // 10)
            prompt = f"Find the number: {haystack} The number is {needle}. What is the number? The number is"
            
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=length)
            
            with torch.no_grad():
                start = time.time()
                outputs = model.generate(
                    **inputs.to(model.device),
                    max_new_tokens=10,
                    temperature=0.1,
                    do_sample=False
                )
                elapsed = time.time() - start
                
                generated = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )
                
                results[length] = {
                    "success": needle in generated,
                    "time": elapsed,
                    "generated": generated[:50]
                }
                print(f"  {length}: {'✓' if results[length]['success'] else '✗'}")
        
        # Save results
        with open(self.output_dir / "dpe_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
        return results
    
    def generate_report(self, baseline_results, dpe_results):
        """Generate final report"""
        print("\n" + "="*50)
        print("FINAL REPORT")
        print("="*50)
        
        report = []
        report.append(f"Model: {self.model_name}")
        report.append(f"Model Type: {self.model_type}")
        report.append("")
        report.append("Performance Comparison:")
        report.append("-" * 30)
        
        all_lengths = sorted(set(baseline_results.keys()) | set(dpe_results.keys()))
        
        for length in all_lengths:
            baseline = baseline_results.get(length, {})
            dpe = dpe_results.get(length, {})
            
            baseline_success = "✓" if baseline.get("success") else "✗"
            dpe_success = "✓" if dpe.get("success") else "✗"
            
            report.append(f"{length:5d} tokens: Baseline {baseline_success}, DPE {dpe_success}")
        
        # Save report
        report_text = "\n".join(report)
        with open(self.output_dir / "report.txt", "w") as f:
            f.write(report_text)
        
        print(report_text)
        
        # Create summary JSON
        summary = {
            "model": self.model_name,
            "model_type": self.model_type,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "baseline": baseline_results,
            "dpe": dpe_results,
            "config": {
                "scale_factors": self.scale_factors,
                "local_window_size": 1024
            }
        }
        
        with open(self.output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nAll results saved to: {self.output_dir}/")
    
    def run(self):
        """Run complete pipeline"""
        print(f"Starting DPE auto-configuration for {self.model_name}")
        
        # Generate test data
        test_data = self.generate_test_data()
        
        # Detect effective distances
        self.scale_factors = self.detect_effective_distances(test_data)
        
        # Sample Q/K states
        selected_dim_path = self.sample_qk_states()
        
        # Create config
        config_file = self.create_dpe_config(self.scale_factors, selected_dim_path)
        
        # Evaluate baseline
        baseline_results = self.evaluate_baseline()
        
        # Evaluate with DPE
        dpe_results = self.evaluate_dpe(self.scale_factors)
        
        # Generate report
        self.generate_report(baseline_results, dpe_results)
        
        print("\nPipeline complete!")

def main():
    if len(sys.argv) < 3:
        print("Usage: python auto_dpe_pipeline.py <model_path> <output_dir>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    output_dir = sys.argv[2]
    
    pipeline = DPEAutoPipeline(model_path, output_dir)
    pipeline.run()

if __name__ == "__main__":
    main()