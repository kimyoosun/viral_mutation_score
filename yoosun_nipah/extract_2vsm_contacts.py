import sys
from pathlib import Path
import numpy as np

# Add interactome to sys.path so we can import contacts.py
sys.path.append('/mnt/mooo/yoosun/army/viral-escape-plm/interactome')
import contacts

def main():
    test_pair = {
        'pdb_id': '2VSM',
        'chain_pathogen': 'A',
        'chain_host': 'B'
    }
    data_dir = Path('/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah')
    
    print("Loading structure...")
    structure = contacts.load_pair_structure(test_pair, data_dir)
    print(f"Structure loaded. Total atoms: {len(structure)}")
    
    print("Computing contacts...")
    contact_map = contacts.compute_contacts(structure)
    print(f"Full contact map shape: {contact_map.shape}")
    
    # Identify lengths of host and pathogen
    host_atoms = structure[structure.chain_id == test_pair['chain_host']]
    path_atoms = structure[structure.chain_id == test_pair['chain_pathogen']]
    
    # Extract unique complete residues (N, CA, C) for each to match compute_contacts logic
    from biotite.structure import get_residue_starts, get_residue_masks
    def get_residues(struc):
        mask = ~struc.hetero
        s = struc[mask]
        res_masks = get_residue_masks(s, get_residue_starts(s))
        residues = []
        for rm in res_masks:
            atom_names = set(s.atom_name[rm])
            if {"N", "CA", "C"}.issubset(atom_names):
                chain_id = s.chain_id[rm][0]
                res_id = s.res_id[rm][0]
                res_name = s.res_name[rm][0]
                residues.append((chain_id, res_id, res_name))
        return residues

    host_residues = get_residues(host_atoms)
    path_residues = get_residues(path_atoms)
    num_host = len(host_residues)
    num_pathogen = len(path_residues)
    
    print(f"Host residues: {num_host}, Pathogen residues: {num_pathogen}")
    
    # Identify interacting residues (where contact_map value == 1 in the inter-molecular region)
    inter_contacts = contact_map[:num_host, num_host:]
    host_idx, path_idx = np.where(inter_contacts == 1)
    
    # Save binding pairs to a CSV file
    import csv
    pairs_csv = data_dir / "2VSM_binding_pairs.csv"
    with open(pairs_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Host_Chain', 'Host_ResID', 'Host_ResName', 'Pathogen_Chain', 'Pathogen_ResID', 'Pathogen_ResName'])
        for h_i, p_i in zip(host_idx, path_idx):
            h_res = host_residues[h_i]
            p_res = path_residues[p_i]
            writer.writerow([h_res[0], h_res[1], h_res[2], p_res[0], p_res[1], p_res[2]])
    print(f"Binding pairs saved to {pairs_csv}")
    
    # Save unique interacting residues per protein to a text file
    unique_host_binders = sorted(list(set([host_residues[i] for i in host_idx])), key=lambda x: x[1])
    unique_path_binders = sorted(list(set([path_residues[i] for i in path_idx])), key=lambda x: x[1])
    
    res_txt = data_dir / "2VSM_binding_residues.txt"
    with open(res_txt, 'w') as f:
        f.write("=== Host (Ephrin-B2) Binding Residues ===\n")
        for res in unique_host_binders:
            f.write(f"Chain {res[0]} | Res {res[2]} {res[1]}\n")
            
        f.write("\n=== Pathogen (NiV-G) Binding Residues ===\n")
        for res in unique_path_binders:
            f.write(f"Chain {res[0]} | Res {res[2]} {res[1]}\n")
    print(f"Unique binding residues list saved to {res_txt}")

    # Save the full contact map array
    output_npy = data_dir / "2VSM_full_contact_map.npy"
    np.save(output_npy, contact_map)
    print(f"Full contact map saved to {output_npy}")

    # Save as PNG image with red boundary lines
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(contact_map, cmap='Greys', interpolation='none', origin='upper')
    
    # Draw red lines to divide the quadrants
    ax.axhline(num_host - 0.5, color='red', linewidth=2, linestyle='--')
    ax.axvline(num_host - 0.5, color='red', linewidth=2, linestyle='--')
    
    # Optionally, draw a red box specifically around the Host-Pathogen intermolecular region (Top-Right)
    # The Host is on the left (x-axis: 0 to num_host), Pathogen on the right (x-axis: num_host to end)
    # So Top-Right quadrant is x: num_host to end, y: 0 to num_host
    total_len = num_host + num_pathogen
    rect1 = patches.Rectangle((num_host - 0.5, -0.5), num_pathogen, num_host, linewidth=3, edgecolor='red', facecolor='none')
    rect2 = patches.Rectangle((-0.5, num_host - 0.5), num_host, num_pathogen, linewidth=3, edgecolor='red', facecolor='none')
    ax.add_patch(rect1)
    ax.add_patch(rect2)
    
    ax.set_title("2VSM Full Contact Map (Host & Pathogen Regions Separated)")
    ax.set_xlabel("Combined Residue Index")
    ax.set_ylabel("Combined Residue Index")
    
    # Add text labels to the axes
    ax.text(num_host / 2, total_len + 10, 'Host', ha='center', va='top', fontsize=12, color='blue', fontweight='bold')
    ax.text(num_host + num_pathogen / 2, total_len + 10, 'Pathogen', ha='center', va='top', fontsize=12, color='blue', fontweight='bold')
    ax.text(-10, num_host / 2, 'Host', ha='right', va='center', rotation=90, fontsize=12, color='blue', fontweight='bold')
    ax.text(-10, num_host + num_pathogen / 2, 'Pathogen', ha='right', va='center', rotation=90, fontsize=12, color='blue', fontweight='bold')
    
    output_png = data_dir / "2VSM_contact_map_with_boxes.png"
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"Contact map image saved to {output_png}")

if __name__ == "__main__":
    main()
