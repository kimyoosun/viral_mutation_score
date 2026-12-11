import os
import sys
import pandas as pd

# Add repository paths to python search path
repo_path = "/mnt/mooo/yoosun/army/viral-escape-plm"
sys.path.append(repo_path)
sys.path.append(os.path.join(repo_path, "MSA_Pairformer"))
sys.path.append(os.path.join(repo_path, "interactome"))

from pairformer_utils import get_paired_msa

def retrieve_msa(virus_name, seq, output_path):
    print(f"Retrieving MSA for {virus_name} (sequence length: {len(seq)})...")
    if os.path.exists(output_path):
        print(f"  MSA file already exists at {output_path}. Skipping retrieval.")
        return True
    
    try:
        # ColabFold MMseqs2 API retrieve
        get_paired_msa(seq, output_path, use_cache=True)
        print(f"  Successfully saved MSA to {output_path}")
        return True
    except Exception as e:
        print(f"  Failed to retrieve MSA for {virus_name}: {e}")
        return False
