import os
import pandas as pd
from scipy.stats import spearmanr

def main():
    csv_path = "/mnt/mooo/yoosun/army/viral-escape-plm/result/msa_pairformer_score/HIV1_BG505_ENV_Haddox_dms/dms_with_pairformer_scores.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Results CSV not found at {csv_path}. Please wait for the evaluation to finish.")
        return

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} DMS variants from {csv_path}")

    # 63 CD4-binding interface residues of gp120 calculated from 1GC1 (within 8.0 Angstroms of CD4)
    interface_sites = {
        104, 108, 121, 122, 123, 124, 125, 196, 197, 254, 255, 256, 274, 277, 278, 279, 
        280, 281, 282, 283, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 373, 
        382, 421, 422, 423, 424, 425, 426, 427, 428, 429, 450, 451, 452, 453, 454, 455, 
        456, 459, 460, 570, 585, 586, 591, 594, 597, 621, 623, 630, 656, 668, 693
    }

    # Split dataset into interface and non-interface
    df_interface = df[df['site'].isin(interface_sites)].copy()
    df_non_interface = df[~df['site'].isin(interface_sites)].copy()

    print(f"Interface variants count: {len(df_interface)} (at {df_interface['site'].nunique()} unique sites)")
    print(f"Non-interface variants count: {len(df_non_interface)} (at {df_non_interface['site'].nunique()} unique sites)")

    # 1. Overall correlation
    rho_v_all, p_v_all = spearmanr(df['Vanilla_Score'], df['effect'])
    rho_l_all, p_l_all = spearmanr(df['LoRA_Score'], df['effect'])

    # 2. Interface correlation
    rho_v_int, p_v_int = spearmanr(df_interface['Vanilla_Score'], df_interface['effect'])
    rho_l_int, p_l_int = spearmanr(df_interface['LoRA_Score'], df_interface['effect'])

    # 3. Non-interface correlation
    rho_v_non, p_v_non = spearmanr(df_non_interface['Vanilla_Score'], df_non_interface['effect'])
    rho_l_non, p_l_non = spearmanr(df_non_interface['LoRA_Score'], df_non_interface['effect'])

    print("\n" + "="*60)
    print("SPEARMAN CORRELATION RESULTS FOR HIV-1 gp120 (BG505)")
    print("="*60)
    print(f"1. ALL RESIDUES (N={len(df)}):")
    print(f"   * Vanilla model:       rho = {rho_v_all:.4f} (p = {p_v_all:.4e})")
    print(f"   * Optimized LoRA:      rho = {rho_l_all:.4f} (p = {p_l_all:.4e})")
    print(f"   * Delta (LoRA-Vanilla): {rho_l_all - rho_v_all:+.4f}")
    print("-"*60)
    print(f"2. CD4 BINDING INTERFACE RESIDUES (N={len(df_interface)}):")
    print(f"   * Vanilla model:       rho = {rho_v_int:.4f} (p = {p_v_int:.4e})")
    print(f"   * Optimized LoRA:      rho = {rho_l_int:.4f} (p = {p_l_int:.4e})")
    print(f"   * Delta (LoRA-Vanilla): {rho_l_int - rho_v_int:+.4f}")
    print("-"*60)
    print(f"3. NON-INTERFACE RESIDUES (N={len(df_non_interface)}):")
    print(f"   * Vanilla model:       rho = {rho_v_non:.4f} (p = {p_v_non:.4e})")
    print(f"   * Optimized LoRA:      rho = {rho_l_non:.4f} (p = {p_l_non:.4e})")
    print(f"   * Delta (LoRA-Vanilla): {rho_l_non - rho_v_non:+.4f}")
    print("="*60)

if __name__ == "__main__":
    main()
