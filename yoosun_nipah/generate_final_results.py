import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Add interactome to sys.path so we can import contacts.py
sys.path.append('/mnt/mooo/yoosun/army/viral-escape-plm/interactome')
import contacts

def main():
    data_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah")
    out_dir = data_dir / "final_result"
    out_dir.mkdir(exist_ok=True)
    
    print("Loading structures and rebuilding residue mapping...")
    test_pair = {'pdb_id': '2VSM', 'chain_pathogen': 'A', 'chain_host': 'B'}
    structure = contacts.load_pair_structure(test_pair, data_dir)
    
    from biotite.structure import get_residue_starts, get_residue_masks
    def get_residues(struc):
        mask = ~struc.hetero
        s = struc[mask]
        res_masks = get_residue_masks(s, get_residue_starts(s))
        residues = []
        for rm in res_masks:
            atom_names = set(s.atom_name[rm])
            if {"N", "CA", "C"}.issubset(atom_names):
                residues.append((s.chain_id[rm][0], s.res_id[rm][0], s.res_name[rm][0]))
        return residues

    host_atoms = structure[structure.chain_id == test_pair['chain_host']]
    path_atoms = structure[structure.chain_id == test_pair['chain_pathogen']]
    
    host_residues = get_residues(host_atoms)
    path_residues = get_residues(path_atoms)
    num_host = len(host_residues)
    num_path = len(path_residues)
    
    # Create mapping from ResID to matrix index
    path_resid2idx = {res[1]: i for i, res in enumerate(path_residues)}
    host_resid2idx = {res[1]: i for i, res in enumerate(host_residues)}
    
    # Load previously generated data
    pairs_csv = data_dir / "2VSM_binding_pairs.csv"
    dms_csv = data_dir / "8G3_mut_effect.csv"
    cmap_npy = data_dir / "2VSM_full_contact_map.npy"
    
    if not pairs_csv.exists() or not cmap_npy.exists():
        print("Required files not found. Please run extract_2vsm_contacts.py first.")
        return
        
    pairs_df = pd.read_csv(pairs_csv)
    contact_path_resids = set(pairs_df['Pathogen_ResID'].unique())
    
    print("Analyzing DMS escape data...")
    dms_df = pd.read_csv(dms_csv)
    
    # Filter for overlapping sites and significant escape mutations (escape_mean > 0.05)
    dangerous_df = dms_df[(dms_df['site'].isin(contact_path_resids)) & (dms_df['escape_mean'] > 0.05)].copy()
    dangerous_df = dangerous_df.sort_values(by=['site', 'escape_mean'], ascending=[True, False])
    
    dangerous_csv = out_dir / "dangerous_escape_mutations.csv"
    dangerous_df[['site', 'wildtype', 'mutant', 'mutation', 'escape_mean']].to_csv(dangerous_csv, index=False)
    print(f"Saved specific dangerous mutations to {dangerous_csv}")
    
    overlap_resids = set(dangerous_df['site'].unique())
    
    print("Generating annotated contact map...")
    contact_map = np.load(cmap_npy)
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot the full contact map
    ax.imshow(contact_map, cmap='Greys', interpolation='none', origin='upper')
    
    # Draw red dividing lines
    ax.axhline(num_host - 0.5, color='red', linewidth=2, linestyle='--')
    ax.axvline(num_host - 0.5, color='red', linewidth=2, linestyle='--')
    
    # Draw red boxes around the inter-molecular regions
    rect1 = patches.Rectangle((num_host - 0.5, -0.5), num_path, num_host, linewidth=3, edgecolor='red', facecolor='none')
    rect2 = patches.Rectangle((-0.5, num_host - 0.5), num_host, num_path, linewidth=3, edgecolor='red', facecolor='none')
    ax.add_patch(rect1)
    ax.add_patch(rect2)
    
    # Plot blue dots on the specific contacts that overlap with dangerous escape mutations
    blue_xs = []
    blue_ys = []
    
    for _, row in pairs_df.iterrows():
        p_resid = row['Pathogen_ResID']
        if p_resid in overlap_resids:
            h_resid = row['Host_ResID']
            h_idx = host_resid2idx.get(h_resid)
            p_idx = path_resid2idx.get(p_resid)
            
            if h_idx is not None and p_idx is not None:
                # Top-Right inter-molecular block
                blue_ys.append(h_idx)
                blue_xs.append(p_idx + num_host)
                # Bottom-Left inter-molecular block
                blue_ys.append(p_idx + num_host)
                blue_xs.append(h_idx)
                
    ax.scatter(blue_xs, blue_ys, color='blue', s=30, label='Critical Escape Contacts', zorder=5)
    
    ax.set_title("2VSM Full Contact Map\n(Blue = Host-Pathogen Contacts with High Escape Mutations)")
    ax.set_xlabel("Combined Residue Index")
    ax.set_ylabel("Combined Residue Index")
    
    total_len = num_host + num_path
    ax.text(num_host / 2, total_len + 10, 'Host', ha='center', va='top', fontsize=12, color='darkred', fontweight='bold')
    ax.text(num_host + num_path / 2, total_len + 10, 'Pathogen', ha='center', va='top', fontsize=12, color='darkred', fontweight='bold')
    ax.text(-10, num_host / 2, 'Host', ha='right', va='center', rotation=90, fontsize=12, color='darkred', fontweight='bold')
    ax.text(-10, num_host + num_path / 2, 'Pathogen', ha='right', va='center', rotation=90, fontsize=12, color='darkred', fontweight='bold')
    
    ax.legend(loc='upper right')
    
    out_png = out_dir / "contact_map_with_critical_escape.png"
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f"Annotated contact map image saved to {out_png}")
    print("Done!")

if __name__ == "__main__":
    main()
