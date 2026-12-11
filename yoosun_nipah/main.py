import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Add interactome to sys.path so we can import contacts.py
sys.path.append('/mnt/mooo/yoosun/army/viral-escape-plm/interactome')
try:
    import contacts
except ImportError:
    print("Warning: Could not import 'contacts' from interactome. Make sure the path is correct.")

def main():
    data_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah")
    out_dir = data_dir / "main_result"
    out_dir.mkdir(exist_ok=True)
    
    escape_csv = data_dir / "8G3_mut_effect.csv"
    func_csv = data_dir / "CHO_bEFNB2_func_effects.csv"
    pairs_csv = data_dir / "2VSM_binding_pairs.csv"
    cmap_npy = data_dir / "2VSM_full_contact_map.npy"
    
    # Check if contact files exist; if not, import and run extract_2vsm_contacts
    if not pairs_csv.exists() or not cmap_npy.exists():
        print("Required contact map files not found. Running extract_2vsm_contacts.py first...")
        sys.path.append(str(data_dir))
        import extract_2vsm_contacts
        extract_2vsm_contacts.main()
        
    # 1. Load data
    print("Loading datasets...")
    escape_df = pd.read_csv(escape_csv)
    func_df = pd.read_csv(func_csv)
    pairs_df = pd.read_csv(pairs_csv)
    contact_map = np.load(cmap_npy)
    
    # Clean up column types
    escape_df['site'] = escape_df['site'].astype(int)
    func_df['site'] = func_df['site'].astype(int)
    
    # Exclude wildtype-to-wildtype lines for mutational analysis
    escape_df_clean = escape_df[escape_df['wildtype'] != escape_df['mutant']].dropna(subset=['escape_mean'])
    func_df_clean = func_df[func_df['wildtype'] != func_df['mutant']].dropna(subset=['effect'])
    
    # 2. Merge datasets on site, wildtype, and mutant for scatter plot
    print("Merging escape and functional DMS data...")
    merged_df = pd.merge(
        escape_df_clean, 
        func_df_clean, 
        on=['site', 'wildtype', 'mutant'], 
        suffixes=('_escape', '_func')
    )
    
    # Define thresholds
    ESCAPE_LIMIT = 0.1
    FITNESS_LIMIT = -0.5
    
    # Classify mutations into categories
    def classify_mut(row):
        is_high_escape = row['escape_mean'] >= ESCAPE_LIMIT
        is_high_fitness = row['effect'] >= FITNESS_LIMIT
        
        if is_high_escape and is_high_fitness:
            return 'High Escape & High Fitness (Dangerous)'
        elif is_high_escape and not is_high_fitness:
            return 'High Escape & Low Fitness'
        elif not is_high_escape and is_high_fitness:
            return 'Low Escape & High Fitness'
        else:
            return 'Low Escape & Low Fitness'
            
    merged_df['Category'] = merged_df.apply(classify_mut, axis=1)
    
    # Save the overlap mutations list to CSV
    dangerous_df = merged_df[merged_df['Category'] == 'High Escape & High Fitness (Dangerous)'].copy()
    
    # Calculate distance to top-right corner in normalized space to sort by "top-rightness"
    if len(dangerous_df) > 0:
        esc_min, esc_max = dangerous_df['escape_mean'].min(), dangerous_df['escape_mean'].max()
        eff_min, eff_max = dangerous_df['effect'].min(), dangerous_df['effect'].max()
        
        esc_range = (esc_max - esc_min) if (esc_max - esc_min) > 0 else 1.0
        eff_range = (eff_max - eff_min) if (eff_max - eff_min) > 0 else 1.0
        
        dangerous_df['norm_escape'] = (dangerous_df['escape_mean'] - esc_min) / esc_range
        dangerous_df['norm_effect'] = (dangerous_df['effect'] - eff_min) / eff_range
        
        # Distance to (1, 1) - closer to 0 means closer to top-right corner
        dangerous_df['dist_to_top_right'] = np.sqrt(
            (1 - dangerous_df['norm_escape'])**2 + 
            (1 - dangerous_df['norm_effect'])**2
        )
        dangerous_df = dangerous_df.sort_values(by='dist_to_top_right', ascending=True)
    
    output_csv = out_dir / "high_fitness_escape_mutations.csv"
    columns_to_save = ['site', 'wildtype', 'mutant', 'mutation', 'escape_mean', 'effect', 'effect_std']
    if 'dist_to_top_right' in dangerous_df.columns:
        columns_to_save.append('dist_to_top_right')
    dangerous_df[columns_to_save].to_csv(output_csv, index=False)
    print(f"Found {len(dangerous_df)} dangerous mutations. Sorted list by proximity to top-right corner saved to {output_csv}")
    
    # ==================== PLOT 1: Scatter Plot (Escape vs Fitness) ====================
    print("Generating 2D scatter plot...")
    plt.figure(figsize=(10, 8), dpi=300)
    
    colors = {
        'High Escape & High Fitness (Dangerous)': '#e74c3c', # Red
        'High Escape & Low Fitness': '#e67e22',             # Orange
        'Low Escape & High Fitness': '#3498db',             # Blue
        'Low Escape & Low Fitness': '#bdc3c7'               # Light Grey
    }
    
    # Plot background scatter points for each category
    for cat, color in colors.items():
        sub_df = merged_df[merged_df['Category'] == cat]
        plt.scatter(
            sub_df['effect'], 
            sub_df['escape_mean'], 
            c=color, 
            label=cat, 
            alpha=0.7 if cat.startswith('High') else 0.4,
            edgecolors='w' if cat == 'High Escape & High Fitness (Dangerous)' else 'none',
            linewidths=0.5,
            s=40 if cat.startswith('High') else 20
        )
        
    # Draw hollow circles around points that are in the 2VSM contact map
    contact_pathogen_resids = set(pairs_df['Pathogen_ResID'].unique())
    interface_df = merged_df[merged_df['site'].isin(contact_pathogen_resids)]
    plt.scatter(
        interface_df['effect'],
        interface_df['escape_mean'],
        facecolors='none',
        edgecolors='#2c3e50',  # Dark grey outline
        s=80,                  # Slightly larger than standard dots to encircle them
        linewidths=1.2,
        label='Contact Map Residue (Circle)',
        zorder=3
    )
        
    plt.axvline(x=FITNESS_LIMIT, color='#7f8c8d', linestyle='--', alpha=0.7, label='Fitness Threshold (-0.5)')
    plt.axhline(y=ESCAPE_LIMIT, color='#7f8c8d', linestyle='--', alpha=0.7, label='Escape Threshold (0.1)')
    
    # Label top 15 highest escape dangerous mutations
    top_labeled = dangerous_df.head(15)
    for _, row in top_labeled.iterrows():
        plt.text(
            row['effect'] + 0.05, 
            row['escape_mean'] + 0.005, 
            row['mutation'], 
            fontsize=8, 
            fontweight='bold', 
            color='#2c3e50',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#bdc3c7', alpha=0.8)
        )
        
    plt.title('Nipah Virus G Mutational Landscape:\n8G3 Antibody Escape vs Receptor Binding Fitness (bat EFNB2)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Receptor Binding Fitness (Functional Effect)', fontsize=12)
    plt.ylabel('8G3 Antibody Escape (escape_mean)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.legend(loc='lower left', frameon=True, shadow=True)
    
    output_png_scatter = out_dir / "escape_vs_fitness_scatter.png"
    plt.savefig(output_png_scatter, bbox_inches='tight')
    print(f"Saved scatter plot to {output_png_scatter}")
    
    # ==================== PLOT 2: Contact Map with Overlaps ====================
    print("Generating contact map with escape and fitness overlaps...")
    
    # Load 2VSM structure to retrieve residue counts and mapping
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
    
    path_resid2idx = {res[1]: i for i, res in enumerate(path_residues)}
    host_resid2idx = {res[1]: i for i, res in enumerate(host_residues)}
    
    # Define site-level escape and fitness hotspots
    # Site-level escape: sum of escape_mean > 0.1
    site_escapes = escape_df_clean.groupby('site')['escape_mean'].sum()
    escape_sites = set(site_escapes[site_escapes > 0.1].index)
    
    # Site-level fitness: mean functional effect > -1.0 (tolerable mutational fitness)
    site_fitness = func_df_clean.groupby('site')['effect'].mean()
    fitness_sites = set(site_fitness[site_fitness > -1.0].index)
    
    print(f"Number of escape-sensitive sites: {len(escape_sites)}")
    print(f"Number of fitness-tolerated sites: {len(fitness_sites)}")
    
    fig, ax = plt.subplots(figsize=(12, 12), dpi=300)
    ax.imshow(contact_map, cmap='Greys', interpolation='none', origin='upper')
    
    # Draw dividing lines separating Host and Pathogen
    ax.axhline(num_host - 0.5, color='red', linewidth=2, linestyle='--')
    ax.axvline(num_host - 0.5, color='red', linewidth=2, linestyle='--')
    
    # Draw boxes around the host-pathogen inter-molecular quadrants
    rect1 = patches.Rectangle((num_host - 0.5, -0.5), num_path, num_host, linewidth=3, edgecolor='red', facecolor='none')
    rect2 = patches.Rectangle((-0.5, num_host - 0.5), num_host, num_path, linewidth=3, edgecolor='red', facecolor='none')
    ax.add_patch(rect1)
    ax.add_patch(rect2)
    
    # Gather coordinates for plotting circles
    escape_xs, escape_ys = [], []
    fitness_xs, fitness_ys = [], []
    
    for _, row in pairs_df.iterrows():
        p_resid = row['Pathogen_ResID']
        h_resid = row['Host_ResID']
        
        h_idx = host_resid2idx.get(h_resid)
        p_idx = path_resid2idx.get(p_resid)
        
        if h_idx is not None and p_idx is not None:
            # Overlaps with high escape -> Blue circle
            if p_resid in escape_sites:
                # Top-Right block
                escape_ys.append(h_idx)
                escape_xs.append(p_idx + num_host)
                # Bottom-Left block
                escape_ys.append(p_idx + num_host)
                escape_xs.append(h_idx)
                
            # Overlaps with high fitness -> Red circle
            if p_resid in fitness_sites:
                # Top-Right block
                fitness_ys.append(h_idx)
                fitness_xs.append(p_idx + num_host)
                # Bottom-Left block
                fitness_ys.append(p_idx + num_host)
                fitness_xs.append(h_idx)
                
    # Plot circles with different sizes to allow concentric overlay when overlapping
    ax.scatter(
        escape_xs, escape_ys, 
        facecolors='none', 
        edgecolors='blue', 
        s=120, 
        linewidths=1.5, 
        label='Escape-sensitive Contacts (Blue)', 
        zorder=5
    )
    ax.scatter(
        fitness_xs, fitness_ys, 
        facecolors='none', 
        edgecolors='red', 
        s=40, 
        linewidths=1.5, 
        label='Fitness-tolerant Contacts (Red)', 
        zorder=6
    )
    
    ax.set_title("2VSM Full Contact Map\n(Blue = Escape-sensitive, Red = Fitness-tolerant, Concentric = Both)", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Combined Residue Index", fontsize=12)
    ax.set_ylabel("Combined Residue Index", fontsize=12)
    
    total_len = num_host + num_path
    ax.text(num_host / 2, total_len + 10, 'Host (Ephrin-B2)', ha='center', va='top', fontsize=12, color='darkred', fontweight='bold')
    ax.text(num_host + num_path / 2, total_len + 10, 'Pathogen (NiV-G)', ha='center', va='top', fontsize=12, color='darkred', fontweight='bold')
    ax.text(-10, num_host / 2, 'Host (Ephrin-B2)', ha='right', va='center', rotation=90, fontsize=12, color='darkred', fontweight='bold')
    ax.text(-10, num_host + num_path / 2, 'Pathogen (NiV-G)', ha='right', va='center', rotation=90, fontsize=12, color='darkred', fontweight='bold')
    
    ax.legend(loc='upper right', frameon=True, shadow=True)
    
    output_png_cmap = out_dir / "contact_map_escape_vs_fitness.png"
    plt.savefig(output_png_cmap, bbox_inches='tight')
    print(f"Saved contact map overlay plot to {output_png_cmap}")
    
    print("\nSuccessfully finished! Total 2 PNG files saved in 'main_result' folder.")

if __name__ == "__main__":
    main()
