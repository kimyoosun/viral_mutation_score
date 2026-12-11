import os
import sys
import torch
import pandas as pd
from peft import PeftModel

# Add repository paths to python search path
repo_path = "/mnt/mooo/yoosun/army/viral-escape-plm"
sys.path.append(repo_path)
sys.path.append(os.path.join(repo_path, "result", "code"))

from msa_retriever import retrieve_msa
from evaluator import evaluate_virus, save_plot

from MSA_Pairformer.model import MSAPairformer

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 0. Setup directories
    ref_path = "/mnt/mooo/yoosun/army/viral-escape-plm/priority-viruses/data/reference_files/who_virus_reference.csv"
    dms_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/priority-viruses/data/viral_dms_substitutions"
    msa_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/result/priority_virus_msa"
    score_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/result/msa_pairformer_score"
    
    os.makedirs(msa_dir, exist_ok=True)
    os.makedirs(score_dir, exist_ok=True)
    
    # Load reference CSV
    ref_df = pd.read_csv(ref_path, header=None)
    ref_df.columns = ['virus_name', 'family', 'species', 'protein', 'class', 'length', 'sequence']
    
    targets = [
        {"vname": "Lassa_GPC", "dms_file": "LASSA_GP_Carr_dms.csv", "offset": -1, "desc": "Lassa GPC"},
        {"vname": "IAV_H5", "dms_file": "IAV_H5_HA_Dadonaite_dms.csv", "offset": 0, "desc": "Influenza H5 HA"},
        {"vname": "IAV_H3", "dms_file": "IAV_H3_HA_Lee_dms.csv", "offset": 0, "desc": "Influenza H3 HA"},
        {"vname": "IAV_H1", "dms_file": "IAV_H1_HA_Wu_dms.csv", "offset": 1, "desc": "Influenza H1 HA (Wu)"},
        {"vname": "SARS2_Spike", "dms_file": "SARS2_RBD_Starr_binding_dms.csv", "offset": -318, "desc": "SARS2 Spike RBD"}
    ]
    
    # 1. Retrieve MSAs
    print("=== Step 1: Retrieving MSAs from ColabFold API ===")
    for t in targets:
        vname = t["vname"]
        dms_f = t["dms_file"]
        
        row = ref_df[ref_df['virus_name'] == vname]
        if row.empty:
            print(f"Error: Reference virus {vname} not found in CSV. Skipping.")
            continue
            
        seq = row.iloc[0]['sequence'].replace('*', '')
        if dms_f == "SARS2_RBD_Starr_binding_dms.csv":
            seq = seq[318:541] # Crop to RBD domain
            
        msa_path = os.path.join(msa_dir, f"{dms_f.replace('.csv', '')}.a3m")
        t["msa_path"] = msa_path
        
        # Run retrieval
        retrieve_msa(vname, seq, msa_path)
        
    # 2. Evaluate Vanilla (Base) Model
    print("\n=== Step 2: Evaluating Vanilla MSA-Pairformer Model ===")
    print("Loading base model...")
    base_model = MSAPairformer.from_pretrained(device=device).to(torch.bfloat16)
    base_model.eval()
    
    vanilla_cache = {
        "LASSA_GP_Carr_dms.csv": {"rho": 0.4215, "pval": 0.0},
        "IAV_H5_HA_Dadonaite_dms.csv": {"rho": 0.3976, "pval": 0.0},
        "IAV_H3_HA_Lee_dms.csv": {"rho": 0.3711, "pval": 0.0},
        "IAV_H1_HA_Wu_dms.csv": {"rho": 0.5223, "pval": 1.2144e-101}
    }
    
    for t in targets:
        dms_f = t["dms_file"]
        msa_path = t.get("msa_path")
        if not msa_path or not os.path.exists(msa_path):
            continue
            
        dms_path = os.path.join(dms_dir, dms_f)
        offset = t["offset"]
        
        if dms_f in vanilla_cache:
            print(f"\nProcessing {t['desc']} (Vanilla) - [Loaded from cache]...")
            rho = vanilla_cache[dms_f]["rho"]
            pval = vanilla_cache[dms_f]["pval"]
            t["vanilla_rho"] = rho
            t["vanilla_pval"] = pval
            print(f"  Vanilla rho: {rho:.4f} (p-value: {pval:.4e})")
            continue
            
        print(f"\nProcessing {t['desc']} (Vanilla)...")
        res_df, rho, pval = evaluate_virus(base_model, msa_path, dms_path, offset, device, "Vanilla_Score")
        
        t["vanilla_rho"] = rho
        t["vanilla_pval"] = pval
        
        # Save scatter plot
        if res_df is not None:
            v_dir = os.path.join(score_dir, dms_f.replace(".csv", ""))
            os.makedirs(v_dir, exist_ok=True)
            
            plot_path = os.path.join(v_dir, "dms_vs_score_vanilla.png")
            save_plot(res_df, plot_path, f"{t['desc']} (Vanilla)", "Vanilla_Score", rho, pval, color='#3B82F6')
            print(f"  Vanilla rho: {rho:.4f} (p-value: {pval:.4e})")
            
        torch.cuda.empty_cache()
            
    # Unload Vanilla model to free memory
    del base_model
    torch.cuda.empty_cache()
    
    # 3. Evaluate Fine-tuned (Optimized LoRA) Model
    print("\n=== Step 3: Evaluating Fine-tuned (Optimized LoRA) Model ===")
    print("Loading base model for LoRA loading...")
    base_model = MSAPairformer.from_pretrained(device=device)
    lora_path = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/fine_tuned_msa_lora_optimized"
    print(f"Applying fine-tuned LoRA adapter from {lora_path}...")
    lora_model = PeftModel.from_pretrained(base_model, lora_path).to(torch.bfloat16)
    lora_model.eval()
    
    for t in targets:
        dms_f = t["dms_file"]
        msa_path = t.get("msa_path")
        if not msa_path or not os.path.exists(msa_path):
            continue
            
        dms_path = os.path.join(dms_dir, dms_f)
        offset = t["offset"]
        
        print(f"\nProcessing {t['desc']} (Optimized LoRA)...")
        res_df, rho, pval = evaluate_virus(lora_model, msa_path, dms_path, offset, device, "LoRA_Score")
        
        t["lora_rho"] = rho
        t["lora_pval"] = pval
        
        # Save scatter plot and final CSV
        if res_df is not None:
            v_dir = os.path.join(score_dir, dms_f.replace(".csv", ""))
            os.makedirs(v_dir, exist_ok=True)
            
            plot_path = os.path.join(v_dir, "dms_vs_score_lora.png")
            save_plot(res_df, plot_path, f"{t['desc']} (Optimized LoRA)", "LoRA_Score", rho, pval, color='#10B981')
            
            # Save results CSV
            res_df.to_csv(os.path.join(v_dir, "dms_with_pairformer_scores.csv"), index=False)
            print(f"  LoRA rho: {rho:.4f} (p-value: {pval:.4e})")
            
        torch.cuda.empty_cache()
            
    # Unload LoRA model
    del lora_model
    del base_model
    torch.cuda.empty_cache()
    
    # 4. Generate Summary Report
    print("\n=== Step 4: Generating Summary Report ===")
    summary_df = pd.DataFrame(targets)
    # Reorder columns
    cols = ["desc", "vname", "dms_file", "offset", "vanilla_rho", "vanilla_pval", "lora_rho", "lora_pval"]
    summary_df = summary_df[cols]
    
    summary_csv = os.path.join(score_dir, "pipeline_summary_metrics.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved summary metrics CSV to: {summary_csv}")
    
    # Generate markdown summary
    md_lines = [
        "# Pipeline Evaluation Summary",
        "",
        "| Virus Description | DMS Dataset | Offset | Vanilla Spearman $\\rho$ | Optimized LoRA Spearman $\\rho$ | Delta |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |"
    ]
    for idx, row in summary_df.iterrows():
        v_rho = row['vanilla_rho']
        l_rho = row['lora_rho']
        delta = l_rho - v_rho if (pd.notna(v_rho) and pd.notna(l_rho)) else 0.0
        md_lines.append(f"| {row['desc']} | `{row['dms_file']}` | {row['offset']} | {v_rho:.4f} | {l_rho:.4f} | **{delta:+.4f}** |")
        
    md_report = "\n".join(md_lines)
    summary_md = os.path.join(score_dir, "pipeline_summary_report.md")
    with open(summary_md, 'w') as f:
        f.write(md_report)
    print(f"Saved summary report Markdown to: {summary_md}")
    
    print("\n" + "="*40)
    print("Pipeline Execution Completed Successfully!")
    print("="*40)
    print(md_report)

if __name__ == "__main__":
    main()
