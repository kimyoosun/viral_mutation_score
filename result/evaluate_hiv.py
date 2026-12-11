import os
import sys
import torch
import pandas as pd
from peft import PeftModel

sys.path.append("/mnt/mooo/yoosun/army/viral-escape-plm")
sys.path.append("/mnt/mooo/yoosun/army/viral-escape-plm/result/code")

from msa_retriever import retrieve_msa
from evaluator import evaluate_virus, save_plot
from MSA_Pairformer.model import MSAPairformer

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    dms_path = "/mnt/mooo/yoosun/army/viral-escape-plm/priority-viruses/data/viral_dms_substitutions/HIV1_BG505_ENV_Haddox_dms.csv"
    msa_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/result/priority_virus_msa"
    score_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/result/msa_pairformer_score/HIV1_BG505_ENV_Haddox_dms"
    os.makedirs(msa_dir, exist_ok=True)
    os.makedirs(score_dir, exist_ok=True)
    
    # 1. Reconstruct BG505 wildtype sequence
    print("Reconstructing BG505 Env wildtype sequence...")
    df = pd.read_csv(dms_path)
    seq_list = list(df.iloc[0]['mutated_sequence'])
    seq_list[29] = 'A' # Change Y30 back to A30
    query_seq = "".join(seq_list)
    print(f"Reconstructed sequence length: {len(query_seq)}")
    
    # 2. Retrieve MSA
    msa_path = os.path.join(msa_dir, "HIV1_BG505_ENV_Haddox_dms.a3m")
    print("Retrieving MSA from ColabFold API...")
    retrieve_msa("HIV1_BG505_Env", query_seq, msa_path)
    
    # 3. Evaluate Vanilla
    print("\n=== Step 1: Evaluating Vanilla (Base) Model ===")
    base_model = MSAPairformer.from_pretrained(device=device).to(torch.bfloat16)
    base_model.eval()
    
    res_df_vanilla, rho_v, pval_v = evaluate_virus(base_model, msa_path, dms_path, 0, device, "Vanilla_Score", max_seqs=128)
    print(f"Vanilla Spearman rho: {rho_v:.4f} (p-value: {pval_v:.4e})")
    
    if res_df_vanilla is not None:
        plot_path_v = os.path.join(score_dir, "dms_vs_score_vanilla.png")
        save_plot(res_df_vanilla, plot_path_v, "HIV-1 Env (Vanilla)", "Vanilla_Score", rho_v, pval_v, color='#3B82F6')
        res_df_vanilla.to_csv(os.path.join(score_dir, "dms_with_pairformer_scores.csv"), index=False)
        
    del base_model
    torch.cuda.empty_cache()
    
    # 4. Evaluate Optimized LoRA
    print("\n=== Step 2: Evaluating Fine-tuned (Optimized LoRA) Model ===")
    base_model = MSAPairformer.from_pretrained(device=device)
    lora_path = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/fine_tuned_msa_lora_optimized"
    print(f"Applying fine-tuned LoRA adapter from {lora_path}...")
    lora_model = PeftModel.from_pretrained(base_model, lora_path).to(torch.bfloat16)
    lora_model.eval()
    
    res_df_lora, rho_l, pval_l = evaluate_virus(lora_model, msa_path, dms_path, 0, device, "LoRA_Score", max_seqs=128)
    print(f"LoRA Spearman rho: {rho_l:.4f} (p-value: {pval_l:.4e})")
    
    if res_df_lora is not None:
        plot_path_l = os.path.join(score_dir, "dms_vs_score_lora.png")
        save_plot(res_df_lora, plot_path_l, "HIV-1 Env (Optimized LoRA)", "LoRA_Score", rho_l, pval_l, color='#10B981')
        
        if res_df_vanilla is not None:
            res_df_lora["Vanilla_Score"] = res_df_vanilla["Vanilla_Score"]
            
        # Save results CSV
        res_df_lora.to_csv(os.path.join(score_dir, "dms_with_pairformer_scores.csv"), index=False)
        
    print("\n" + "="*40)
    print("HIV-1 Env Evaluation Completed!")
    print(f"Vanilla rho: {rho_v:.4f}")
    print(f"LoRA rho: {rho_l:.4f}")
    print(f"Delta: {rho_l - rho_v:+.4f}")
    print("="*40)

if __name__ == "__main__":
    main()
