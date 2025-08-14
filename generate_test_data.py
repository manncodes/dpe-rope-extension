#!/usr/bin/env python3

import json
import sys
from pathlib import Path
import random

def generate_niah_data(output_dir, max_length=131072):
    """Generate needle-in-haystack test data following DPE format"""
    
    # Load Paul Graham essays or use synthetic data
    try:
        with open("DPE/dimension_selection/data/PaulGrahamEssays.json", "r") as f:
            essays = json.load(f)
            haystack_text = essays.get("text", "")
    except:
        # Fallback to synthetic haystack
        haystack_text = " ".join([
            "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
        ] * 10000)
    
    test_data = []
    depths = [0.1, 0.25, 0.5, 0.75, 0.9]
    context_lengths = [4096, 8192, 16384, 32768, 65536, 131072]
    
    for length in context_lengths:
        for depth in depths:
            # Generate 4 needles
            needles = [str(random.randint(100000, 999999)) for _ in range(4)]
            
            # Create haystack of appropriate length
            words = haystack_text.split()[:length // 5]
            
            # Insert needles at different positions
            for i, needle in enumerate(needles):
                position = int(len(words) * (depth + i * 0.02))
                position = min(position, len(words) - 10)
                words.insert(position, f"The magic number is {needle}.")
            
            test_case = {
                "prompt": " ".join(words),
                "needles": needles,
                "depth": depth,
                "context_length": length
            }
            test_data.append(test_case)
    
    output_file = Path(output_dir) / "niah_test_data.json"
    with open(output_file, "w") as f:
        json.dump(test_data, f, indent=2)
    
    print(f"Generated {len(test_data)} test cases")
    return output_file

if __name__ == "__main__":
    model_path = sys.argv[1]
    output_dir = sys.argv[2]
    generate_niah_data(output_dir)