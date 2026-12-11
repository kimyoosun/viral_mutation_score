import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import biotite.structure as bs
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
import biotite.sequence as seq
import biotite.sequence.align as align
from pathlib import Path

# Append interactome path to import compute_contacts
sys.path.append("/mnt/mooo/yoosun/army/viral-escape-plm/interactome")
try:
    from contacts import compute_contacts, plot_complex_contact_map
except ImportError:
    print("Error: Could not import contact calculation modules from interactome repository.")
    sys.exit(1)

def get_sequence_from_structure(atoms):
    atoms_filtered = atoms[bs.filter_canonical_amino_acids(atoms)]
    res_ids = []
    res_names = []
    seen = set()
    for atom in atoms_filtered:
        res_key = (atom.res_id, atom.ins_code)
        if res_key not in seen:
            seen.add(res_key)
            res_ids.append(res_key)
            res_names.append(atom.res_name)
    aa3_to_aa1 = {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
        'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
        'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
    }
    seq_str = "".join([aa3_to_aa1.get(r, 'X') for r in res_names])
    return seq_str, res_ids

def get_alignment_mapping(seq1_str, res_ids1, seq2_str, res_ids2):
    s1 = seq.ProteinSequence(seq1_str)
    s2 = seq.ProteinSequence(seq2_str)
    matrix = align.SubstitutionMatrix.std_protein_matrix()
    alignments = align.align_optimal(s1, s2, matrix, gap_penalty=-10)
    alignment = alignments[0]
    mapping = {}
    trace = alignment.trace
    for i, j in trace:
        if i != -1 and j != -1:
            mapping[res_ids1[i]] = res_ids2[j]
    return mapping

def filter_atoms_by_keys(atoms, keys):
    mask = np.array([((atom.res_id, atom.ins_code) in keys) for atom in atoms])
    return atoms[mask]

def reorder_structure(atoms, ordered_keys):
    atom_list = []
    for key in ordered_keys:
        res_atoms = atoms[(atoms.res_id == key[0]) & (atoms.ins_code == key[1])]
        if len(res_atoms) > 0:
            atom_list.append(res_atoms)
    return bs.concatenate(atom_list) if atom_list else atoms

def main():
    pred_path = "/mnt/mooo/yoosun/army/viral-escape-plm/result/colabfold_pdb_structure/lassa_32386_unrelaxed_alphafold2_multimer_v3_model_1_seed_000.pdb"
    cif_path = "/mnt/mooo/yoosun/army/viral-escape-plm/result/gt_pdb_structure/6I2K.cif"
    output_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/result/contact_map_result")
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading predicted structure (EV71 VP1 - SCARB2)...")
    pred_structure = pdb.PDBFile.read(pred_path).get_structure(model=1)
    # pred: Chain A is VP1 (Pathogen), Chain B is SCARB2 (Host)
    pred_vp1 = pred_structure[pred_structure.chain_id == 'A']
    pred_scarb2 = pred_structure[pred_structure.chain_id == 'B']
    
    print("Loading real structure (6I2K)...")
    cif_file = pdbx.CIFFile.read(cif_path)
    real_structure = pdbx.get_structure(cif_file, model=1)
    # real: Chain A is VP1 (Pathogen), Chain E is SCARB2 (Host)
    real_vp1 = real_structure[real_structure.chain_id == 'A']
    real_scarb2 = real_structure[real_structure.chain_id == 'E']
    
    print("Aligning VP1 sequences...")
    p_seq, p_res = get_sequence_from_structure(pred_vp1)
    r_seq, r_res = get_sequence_from_structure(real_vp1)
    vp1_mapping = get_alignment_mapping(p_seq, p_res, r_seq, r_res)
    
    print("Aligning SCARB2 sequences...")
    ph_seq, ph_res = get_sequence_from_structure(pred_scarb2)
    rh_seq, rh_res = get_sequence_from_structure(real_scarb2)
    scarb2_mapping = get_alignment_mapping(ph_seq, ph_res, rh_seq, rh_res)
    
    print(f"Mapped VP1 residues: {len(vp1_mapping)} / {len(p_res)} (pred) & {len(r_res)} (real)")
    print(f"Mapped SCARB2 residues: {len(scarb2_mapping)} / {len(ph_res)} (pred) & {len(rh_res)} (real)")
    
    # Filter both structures to only keep aligned residues
    pred_vp1_filt = filter_atoms_by_keys(pred_vp1, set(vp1_mapping.keys()))
    real_vp1_filt = filter_atoms_by_keys(real_vp1, set(vp1_mapping.values()))
    
    pred_scarb2_filt = filter_atoms_by_keys(pred_scarb2, set(scarb2_mapping.keys()))
    real_scarb2_filt = filter_atoms_by_keys(real_scarb2, set(scarb2_mapping.values()))
    
    # Re-order structures to ensure matched residue alignment order
    ordered_pred_vp1_keys = [k for k in p_res if k in vp1_mapping]
    ordered_real_vp1_keys = [vp1_mapping[k] for k in ordered_pred_vp1_keys]
    
    ordered_pred_scarb2_keys = [k for k in ph_res if k in scarb2_mapping]
    ordered_real_scarb2_keys = [scarb2_mapping[k] for k in ordered_pred_scarb2_keys]
    
    pred_vp1_final = reorder_structure(pred_vp1_filt, ordered_pred_vp1_keys)
    real_vp1_final = reorder_structure(real_vp1_filt, ordered_real_vp1_keys)
    
    pred_scarb2_final = reorder_structure(pred_scarb2_filt, ordered_pred_scarb2_keys)
    real_scarb2_final = reorder_structure(real_scarb2_filt, ordered_real_scarb2_keys)
    
    # Unify chain_id and res_id for exact matrix alignment
    def unify_ids(vp1_atoms, scarb2_atoms):
        unique_scarb2 = sorted(list(set(scarb2_atoms.res_id)))
        scarb2_map = {old: idx+1 for idx, old in enumerate(unique_scarb2)}
        scarb2_atoms.chain_id = np.full(len(scarb2_atoms), 'H')
        scarb2_atoms.res_id = np.array([scarb2_map[old] for old in scarb2_atoms.res_id])
        
        unique_vp1 = sorted(list(set(vp1_atoms.res_id)))
        vp1_map = {old: idx+1 for idx, old in enumerate(unique_vp1)}
        vp1_atoms.chain_id = np.full(len(vp1_atoms), 'P')
        vp1_atoms.res_id = np.array([vp1_map[old] for old in vp1_atoms.res_id])
        
    unify_ids(pred_vp1_final, pred_scarb2_final)
    unify_ids(real_vp1_final, real_scarb2_final)
    
    # Concatenate host (SCARB2) first, pathogen (VP1) second
    combined_pred = bs.concatenate([pred_scarb2_final, pred_vp1_final])
    combined_real = bs.concatenate([real_scarb2_final, real_vp1_final])
    
    host_res_count = len(ordered_pred_scarb2_keys)
    vp1_res_count = len(ordered_pred_vp1_keys)
    total_res_count = host_res_count + vp1_res_count
    
    print(f"Combined residue lengths: Host={host_res_count}, Pathogen={vp1_res_count}")
    
    print("Computing contacts...")
    pred_contacts = compute_contacts(combined_pred, distance_threshold=8.0)
    real_contacts = compute_contacts(combined_real, distance_threshold=8.0)
    
    print(f"Pred contacts shape: {pred_contacts.shape}, Real contacts shape: {real_contacts.shape}")
    
    chain_breaks = [host_res_count]
    print("Plotting comparison contact map...")
    fig, precision = plot_complex_contact_map(
        pred_contacts=pred_contacts,
        true_contacts=real_contacts,
        breaks=chain_breaks,
        title="EV71-SCARB2: ColabFold vs Real 6I2K"
    )
    
    plot_output = output_dir / "colabfold_vs_real_contact.png"
    fig.savefig(plot_output, dpi=150)
    print(f"Comparison plot saved to: {plot_output}")
    print(f"Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
