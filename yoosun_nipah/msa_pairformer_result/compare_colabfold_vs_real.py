import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import biotite.structure as bs
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../interactome')))
try:
    from contacts import compute_contacts, plot_complex_contact_map
except ImportError:
    sys.path.append(os.path.abspath('../../interactome'))
    from contacts import compute_contacts, plot_complex_contact_map

def main():
    pdb_path = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/msa_pairformer_result/result/test_96609_unrelaxed_alphafold2_multimer_v3_model_1_seed_000.pdb"
    cif_path = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/2VSM.cif"
    output_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/msa_pairformer_result/result")
    
    print("Loading predicted structure...")
    pred_structure = pdb.PDBFile.read(pdb_path).get_structure(model=1)
    
    # In ColabFold predicted PDB: Host is A, Pathogen is B
    pred_host = pred_structure[pred_structure.chain_id == 'A']
    pred_pathogen = pred_structure[pred_structure.chain_id == 'B']
    
    print(f"Pred Host atoms: {len(pred_host)}, Pred Pathogen atoms: {len(pred_pathogen)}")
    combined_pred = bs.concatenate([pred_host, pred_pathogen])
    pred_contacts = compute_contacts(combined_pred, distance_threshold=8.0)
    
    print("Loading real 2VSM structure...")
    real_structure = pdbx.get_structure(pdbx.CIFFile.read(cif_path), model=1)
    
    # In real 2VSM CIF: Host is B, Pathogen is A
    real_host = real_structure[real_structure.chain_id == 'B']
    real_pathogen = real_structure[real_structure.chain_id == 'A']
    
    print(f"Real Host atoms: {len(real_host)}, Real Pathogen atoms: {len(real_pathogen)}")
    combined_real = bs.concatenate([real_host, real_pathogen])
    real_contacts = compute_contacts(combined_real, distance_threshold=8.0)
    
    # Get residue break
    filtered_host = pred_host[bs.filter_canonical_amino_acids(pred_host)]
    host_res_count = len(np.unique(filtered_host.res_id))
    chain_breaks = [host_res_count]
    
    print(f"Residue count for break: {host_res_count}")
    print("Plotting comparison contact map...")
    fig, precision = plot_complex_contact_map(
        pred_contacts=pred_contacts,
        true_contacts=real_contacts,
        breaks=chain_breaks,
        title="ColabFold (AF-Multimer v3) vs Real 2VSM"
    )
    
    plot_output = output_dir / "colabfold_vs_real_contact.png"
    fig.savefig(plot_output, dpi=150)
    print(f"Comparison plot saved to: {plot_output}")
    print(f"Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
