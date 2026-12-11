import os
import sys
import re
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import one_hot
from torch.amp import autocast
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add repository paths to python search path
repo_path = "/mnt/mooo/yoosun/army/viral-escape-plm"
sys.path.append(repo_path)
sys.path.append(os.path.join(repo_path, "MSA_Pairformer"))

from peft import PeftModel
from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import aa2tok_d, prepare_msa_masks, MSA

def main():
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # File paths
    msa_file = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/test_nipah_g_single.a3m"
    dms_file = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/CHO_bEFNB2_func_effects.csv"
    output_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/msa_pairformer_result/result"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load MSA
    print("Loading single-chain MSA...")
    msa_obj = MSA(
        msa_file_path=msa_file,
        max_seqs=512,
        max_length=10240,
        diverse_select_method="none",
        hhfilter_kwargs={"binary": "hhfilter"}
    )
    
    # 2. Initialize model with LoRA adapter
    print("Loading base model...")
    base_model = MSAPairformer.from_pretrained(device=device)
    print("Applying fine-tuned LoRA adapter from /mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/fine_tuned_msa_lora_optimized ...")
    model = PeftModel.from_pretrained(base_model, '/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/fine_tuned_msa_lora_optimized').to(torch.bfloat16)
    model.eval()
    
    # 3. Load DMS data and filter
    print("Loading and preprocessing DMS data...")
    dms_df = pd.read_csv(dms_file)
    print(f"Loaded {len(dms_df)} raw DMS rows.")
    # Remove stop codons
    dms_df = dms_df[(dms_df['wildtype'] != '*') & (dms_df['mutant'] != '*')].copy()
    print(f"DMS rows without stop codons: {len(dms_df)}")
    
    # Mapping logic:
    # Query starts at site 71, so index = site - 71
    dms_df['n0_idx'] = dms_df['site'] - 71
    
    # Verify WT residues match MSA query
    query_seq = "".join(msa_obj.select_diverse_msa[0])
    print(f"Query sequence length: {len(query_seq)}")
    for idx, row in dms_df.iterrows():
        site = row['site']
        wt = row['wildtype']
        n0_idx = row['n0_idx']
        assert query_seq[n0_idx] == wt, f"WT mismatch at site {site}: CSV wt={wt}, query[{n0_idx}]={query_seq[n0_idx]}"
    print("All WT residues successfully verified against MSA query sequence!")
    
    # 4. Prepare masks
    msa_tokenized_t = msa_obj.diverse_tokenized_msa
    print(f"Tokenized MSA shape: {msa_tokenized_t.shape}")
    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tokenized_t.unsqueeze(0))
    mask = mask.to(device)
    msa_mask = msa_mask.to(device)
    full_mask = full_mask.to(device)
    pairwise_mask = pairwise_mask.to(device)
    
    # 5. Score unique positions
    unique_idxs = sorted(dms_df['n0_idx'].unique())
    print(f"Scoring {len(unique_idxs)} unique residue positions using optimized LoRA model...")
    
    position_probs = {}
    n_tokens = len(aa2tok_d)
    
    for idx in tqdm(unique_idxs, desc="Scoring positions"):
        tokenized_msa_masked_t = msa_tokenized_t.clone()
        tokenized_msa_masked_t[0, idx] = aa2tok_d['<mask>']
        
        with torch.no_grad():
            msa_masked_onehot_t = one_hot(tokenized_msa_masked_t, num_classes=n_tokens).bfloat16().unsqueeze(0).to(device)
            with autocast(dtype=torch.bfloat16, device_type="cuda"):
                outputs = model(
                    msa=msa_masked_onehot_t,
                    return_seq_weights=False,
                    return_contacts=False,
                    query_only=True,
                    mask=mask,
                    msa_mask=msa_mask,
                    full_mask=full_mask,
                    pairwise_mask=pairwise_mask,
                    complex_chain_break_indices=None
                )
                logits = outputs['logits']
                log_probs = torch.log_softmax(logits, dim=-1) # shape: (1, 1, seq_len, vocab_size)
                # Save the log probabilities for the query sequence at the masked position
                position_probs[idx] = log_probs[0, 0, idx].detach().cpu().float().numpy()
                
    # 6. Apply scoring function
    def get_mut_score(row):
        idx = row['n0_idx']
        wt_tok = aa2tok_d[row['wildtype']]
        mt_tok = aa2tok_d[row['mutant']]
        probs = position_probs[idx]
        return probs[mt_tok] - probs[wt_tok]
        
    dms_df['MSA_Pairformer_Score'] = dms_df.apply(get_mut_score, axis=1)
    
    # 7. Compute Spearman Correlation
    rho, pval = spearmanr(dms_df['MSA_Pairformer_Score'], dms_df['effect'])
    print(f"\nSpearman Correlation Results for Single-Chain MSA (Optimized LoRA Model):")
    print(f"Spearman rho: {rho:.4f}")
    print(f"p-value: {pval:.4e}")
    
    # Also evaluate on the structural (modeled) region only, to compare directly with the complex MSA!
    modeled_mask = dms_df['site'].apply(lambda s: (188 <= s <= 207) or (211 <= s <= 602))
    modeled_df = dms_df[modeled_mask]
    rho_mod, pval_mod = spearmanr(modeled_df['MSA_Pairformer_Score'], modeled_df['effect'])
    print(f"\nSpearman Correlation in structural region (Optimized LoRA Model, 188-207, 211-602):")
    print(f"Spearman rho: {rho_mod:.4f}")
    print(f"p-value: {pval_mod:.4e}")
    
    # 8. Save CSV results
    csv_output = os.path.join(output_dir, "dms_with_pairformer_scores_single_lora_optimized.csv")
    dms_df.to_csv(csv_output, index=False)
    print(f"Saved predictions CSV to: {csv_output}")
    
    # 9. Plotting
    plt.figure(figsize=(7, 6))
    plt.scatter(dms_df['effect'], dms_df['MSA_Pairformer_Score'], alpha=0.4, color='#10B981', edgecolors='none')
    plt.xlabel("DMS Fitness Effect (experimental)", fontsize=12)
    plt.ylabel("MSA-Pairformer Score (predicted log-likelihood diff)", fontsize=12)
    plt.title(f"Nipah G DMS vs Single-Chain MSA-Pairformer (Optimized LoRA)\nSpearman's " + r"$\rho$" + f" = {rho:.4f} (p = {pval:.4e})", fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plot_output = os.path.join(output_dir, "msa_pairformer_single_lora_optimized_vs_dms_scatter.png")
    plt.savefig(plot_output, dpi=150)
    plt.close()
    print(f"Saved scatter plot to: {plot_output}")

if __name__ == "__main__":
    main()
