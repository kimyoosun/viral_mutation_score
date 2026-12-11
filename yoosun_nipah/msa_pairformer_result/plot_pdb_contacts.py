import argparse
import numpy as np
import matplotlib.pyplot as plt
import biotite.structure as bs
import biotite.structure.io.pdb as pdb
import os
import sys

# Append interactome path to import compute_contacts
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../interactome')))
try:
    from contacts import compute_contacts
except ImportError:
    # Fallback to local import if run from different path
    sys.path.append(os.path.abspath('../../interactome'))
    from contacts import compute_contacts

def main():
    parser = argparse.ArgumentParser(description="Generate contact map from a PDB file (e.g. ColabFold output)")
    parser.add_argument("--pdb_path", type=str, required=True, help="Path to the PDB file")
    parser.add_argument("--chain_host", type=str, required=True, help="Chain ID of the host protein")
    parser.add_argument("--chain_pathogen", type=str, required=True, help="Chain ID of the pathogen protein")
    parser.add_argument("--output_path", type=str, default="contact_map.png", help="Path to save the generated plot")
    parser.add_argument("--threshold", type=float, default=8.0, help="Distance threshold in Angstroms (default: 8.0)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdb_path):
        print(f"Error: PDB file not found at {args.pdb_path}")
        sys.exit(1)
        
    print(f"Reading PDB file: {args.pdb_path}")
    pdb_file = pdb.PDBFile.read(args.pdb_path)
    structure = pdb_file.get_structure(model=1)
    
    # Filter only for host and pathogen chains
    host_atoms = structure[structure.chain_id == args.chain_host]
    pathogen_atoms = structure[structure.chain_id == args.chain_pathogen]
    
    if len(host_atoms) == 0:
        print(f"Error: Host chain {args.chain_host} not found in PDB.")
        sys.exit(1)
    if len(pathogen_atoms) == 0:
        print(f"Error: Pathogen chain {args.chain_pathogen} not found in PDB.")
        sys.exit(1)
        
    # Concatenate structures in correct order
    combined_structure = bs.concatenate([host_atoms, pathogen_atoms])
    
    # Calculate residue counts for break line
    filtered_host = host_atoms[bs.filter_canonical_amino_acids(host_atoms)]
    filtered_pathogen = pathogen_atoms[bs.filter_canonical_amino_acids(pathogen_atoms)]
    
    host_res_count = len(np.unique(filtered_host.res_id))
    pathogen_res_count = len(np.unique(filtered_pathogen.res_id))
    total_res_count = host_res_count + pathogen_res_count
    
    print(f"Host residues: {host_res_count}, Pathogen residues: {pathogen_res_count}")
    print(f"Total residues: {total_res_count}")
    
    # Compute contacts
    print("Computing contacts...")
    contacts = compute_contacts(combined_structure, distance_threshold=args.threshold)
    
    # Plot contact map
    print("Plotting contact map...")
    fig, ax = plt.subplots(figsize=(8, 8))
    
    contact_indices = np.where(contacts > 0.5)
    ax.scatter(contact_indices[1], contact_indices[0], c='#30468a', s=10, edgecolors='none')
    
    # Draw chain boundary lines
    ax.axhline(y=host_res_count, color='black', linestyle='--', linewidth=1.5)
    ax.axvline(x=host_res_count, color='black', linestyle='--', linewidth=1.5)
    
    ax.set_xlim(0, total_res_count)
    ax.set_ylim(total_res_count, 0)
    ax.set_aspect('equal')
    ax.set_title(f"Contact Map from {os.path.basename(args.pdb_path)}\nThreshold: {args.threshold} Å", fontsize=14)
    
    plt.tight_layout()
    fig.savefig(args.output_path, dpi=150)
    print(f"Contact map saved to: {args.output_path}")

if __name__ == "__main__":
    main()
