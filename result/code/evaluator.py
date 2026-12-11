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

from MSA_Pairformer.dataset import aa2tok_d, prepare_msa_masks, MSA

def evaluate_virus(model, msa_file, dms_file, offset, device, score_col_name, max_seqs=512):
    # 1. Load MSA
    msa_obj = MSA(
        msa_file_path=msa_file,
        max_seqs=max_seqs,
        max_length=10240,
        diverse_select_method="none",
        hhfilter_kwargs={"binary": "hhfilter"}
    )
    query_seq = "".join(msa_obj.select_diverse_msa[0])
    
    # 2. Load DMS data and filter
    dms_df = pd.read_csv(dms_file)
    # Remove stop codons
    dms_df = dms_df[(dms_df['mutant'] != '*')].copy()
    if 'wildtype' not in dms_df.columns or 'mutant_aa' not in dms_df.columns or 'site' not in dms_df.columns:
        # If the file format is 'mutant' column containing Q71Y
        # Parse it
        parsed_dms = []
        for idx, row in dms_df.iterrows():
            m = re.match(r'^([A-Z])([0-9]+)([A-Z])$', str(row['mutant']))
            if m:
                wt, pos_str, mut = m.groups()
                parsed_dms.append({
                    'wildtype': wt,
                    'site': int(pos_str),
                    'mutant_aa': mut,
                    'effect': row.get('DMS_score', row.get('effect', 0.0))
                })
        dms_df = pd.DataFrame(parsed_dms)
        
    # Map index using offset
    dms_df['n0_idx'] = dms_df['site'] - 1 + offset
    
    # Keep only positions falling inside the query sequence bounds
    dms_df = dms_df[(dms_df['n0_idx'] >= 0) & (dms_df['n0_idx'] < len(query_seq))].copy()
    
    # Filter where wildtype matches query sequence
    valid_mask = dms_df.apply(lambda r: query_seq[r['n0_idx']] == r['wildtype'], axis=1)
    dms_df = dms_df[valid_mask].copy()
    
    if len(dms_df) == 0:
        print(f"Warning: No matching residues found for offset {offset}. Skipping.")
        return None, 0.0, 1.0
        
    # 3. Prepare masks
    msa_tokenized_t = msa_obj.diverse_tokenized_msa[:max_seqs]
    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(msa_tokenized_t.unsqueeze(0))
    mask = mask.to(device)
    msa_mask = msa_mask.to(device)
    full_mask = full_mask.to(device)
    pairwise_mask = pairwise_mask.to(device)
    
    # 4. Score unique positions
    unique_idxs = sorted(dms_df['n0_idx'].unique())
    position_probs = {}
    n_tokens = len(aa2tok_d)
    
    for idx in tqdm(unique_idxs, desc=f"Scoring {score_col_name}"):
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
                log_probs = torch.log_softmax(logits, dim=-1)
                position_probs[idx] = log_probs[0, 0, idx].detach().cpu().float().numpy()
                
    # 5. Score mutants
    def get_mut_score(row):
        idx = row['n0_idx']
        wt_tok = aa2tok_d[row['wildtype']]
        mt_tok = aa2tok_d[row['mutant_aa']]
        probs = position_probs[idx]
        return probs[mt_tok] - probs[wt_tok]
        
    dms_df[score_col_name] = dms_df.apply(get_mut_score, axis=1)
    
    # 6. Calculate correlation
    rho, pval = spearmanr(dms_df[score_col_name], dms_df['effect'])
    return dms_df, rho, pval

def save_plot(dms_df, plot_path, title, score_col_name, rho, pval, color='#3B82F6'):
    plt.figure(figsize=(7, 6))
    plt.scatter(dms_df['effect'], dms_df[score_col_name], alpha=0.4, color=color, edgecolors='none')
    plt.xlabel("DMS Fitness Effect (experimental)", fontsize=12)
    plt.ylabel("MSA-Pairformer Score (predicted log-likelihood diff)", fontsize=12)
    plt.title(f"{title}\nSpearman's " + r"$\rho$" + f" = {rho:.4f} (p = {pval:.4e})", fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
