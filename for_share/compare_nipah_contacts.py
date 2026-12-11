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
    if len(sys.argv) < 2:
        print("Usage: python compare_nipah_contacts.py <path_to_predicted_pdb>")
        sys.exit(1)
        
    pred_path = sys.argv[1]
    
    # Ground truth 2VSM.cif is located in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    gt_path = os.path.join(script_dir, "2VSM.cif")
    
    if not os.path.exists(gt_path):
        print(f"Error: Ground truth file 2VSM.cif not found in {script_dir}")
        sys.exit(1)
        
    # Save the output plot next to the predicted PDB file
    pred_dir = os.path.dirname(os.path.abspath(pred_path))
    output_dir = Path(pred_dir)
    
    print(f"Loading predicted structure from {pred_path}...")
    pred_structure = pdb.PDBFile.read(pred_path).get_structure(model=1)
    pred_chains = sorted(list(set(pred_structure.chain_id)))
    print(f"Predicted structure chains: {pred_chains}")
    
    print(f"Loading ground truth structure 2VSM from {gt_path}...")
    cif_file = pdbx.CIFFile.read(gt_path)
    real_structure = pdbx.get_structure(cif_file, model=1)
    
    # Ground truth: Chain A is Nipah G, Chain B is Ephrin-B2
    real_nipah = real_structure[real_structure.chain_id == 'A']
    real_ephrin = real_structure[real_structure.chain_id == 'B']
    
    r_nipah_seq, r_nipah_res = get_sequence_from_structure(real_nipah)
    r_ephrin_seq, r_ephrin_res = get_sequence_from_structure(real_ephrin)
    
    # Identify which predicted chain is Nipah G and which is Ephrin-B2 by sequence alignment
    best_nipah_chain = None
    best_nipah_score = -999999
    best_nipah_mapping = None
    best_nipah_p_res = None
    
    best_ephrin_chain = None
    best_ephrin_score = -999999
    best_ephrin_mapping = None
    best_ephrin_p_res = None
    
    for c in pred_chains:
        pred_chain_atoms = pred_structure[pred_structure.chain_id == c]
        p_seq, p_res = get_sequence_from_structure(pred_chain_atoms)
        if len(p_seq) == 0:
            continue
            
        # Align to Nipah G
        s_pred = seq.ProteinSequence(p_seq)
        s_nipah = seq.ProteinSequence(r_nipah_seq)
        matrix = align.SubstitutionMatrix.std_protein_matrix()
        nipah_align = align.align_optimal(s_pred, s_nipah, matrix, gap_penalty=-10)[0]
        nipah_score = nipah_align.score
        
        # Align to Ephrin-B2
        s_ephrin = seq.ProteinSequence(r_ephrin_seq)
        ephrin_align = align.align_optimal(s_pred, s_ephrin, matrix, gap_penalty=-10)[0]
        ephrin_score = ephrin_align.score
        
        print(f"Chain {c} (length {len(p_seq)}): Nipah G align score = {nipah_score}, Ephrin-B2 align score = {ephrin_score}")
        
        # We assign to whichever has the higher score
        if nipah_score > ephrin_score:
            if nipah_score > best_nipah_score:
                best_nipah_score = nipah_score
                best_nipah_chain = c
                best_nipah_p_res = p_res
        else:
            if ephrin_score > best_ephrin_score:
                best_ephrin_score = ephrin_score
                best_ephrin_chain = c
                best_ephrin_p_res = p_res
                
    if not best_nipah_chain or not best_ephrin_chain or best_nipah_chain == best_ephrin_chain:
        print("Error: Could not uniquely identify Nipah G and Ephrin-B2 chains in prediction.")
        sys.exit(1)
        
    print(f"Identified Nipah G as Chain {best_nipah_chain} (alignment score: {best_nipah_score})")
    print(f"Identified Ephrin-B2 as Chain {best_ephrin_chain} (alignment score: {best_ephrin_score})")
    
    pred_nipah = pred_structure[pred_structure.chain_id == best_nipah_chain]
    pred_ephrin = pred_structure[pred_structure.chain_id == best_ephrin_chain]
    
    p_nipah_seq, _ = get_sequence_from_structure(pred_nipah)
    p_ephrin_seq, _ = get_sequence_from_structure(pred_ephrin)
    
    nipah_mapping = get_alignment_mapping(p_nipah_seq, best_nipah_p_res, r_nipah_seq, r_nipah_res)
    ephrin_mapping = get_alignment_mapping(p_ephrin_seq, best_ephrin_p_res, r_ephrin_seq, r_ephrin_res)
    
    print(f"Mapped Nipah G residues: {len(nipah_mapping)} / {len(best_nipah_p_res)} (pred) & {len(r_nipah_res)} (real)")
    print(f"Mapped Ephrin-B2 residues: {len(ephrin_mapping)} / {len(best_ephrin_p_res)} (pred) & {len(r_ephrin_res)} (real)")
    
    # Filter both structures to only keep aligned residues
    pred_nipah_filt = filter_atoms_by_keys(pred_nipah, set(nipah_mapping.keys()))
    real_nipah_filt = filter_atoms_by_keys(real_nipah, set(nipah_mapping.values()))
    
    pred_ephrin_filt = filter_atoms_by_keys(pred_ephrin, set(ephrin_mapping.keys()))
    real_ephrin_filt = filter_atoms_by_keys(real_ephrin, set(ephrin_mapping.values()))
    
    # Re-order structures to ensure matched residue alignment order
    ordered_pred_nipah_keys = [k for k in best_nipah_p_res if k in nipah_mapping]
    ordered_real_nipah_keys = [nipah_mapping[k] for k in ordered_pred_nipah_keys]
    
    ordered_pred_ephrin_keys = [k for k in best_ephrin_p_res if k in ephrin_mapping]
    ordered_real_ephrin_keys = [ephrin_mapping[k] for k in ordered_pred_ephrin_keys]
    
    pred_nipah_final = reorder_structure(pred_nipah_filt, ordered_pred_nipah_keys)
    real_nipah_final = reorder_structure(real_nipah_filt, ordered_real_nipah_keys)
    
    pred_ephrin_final = reorder_structure(pred_ephrin_filt, ordered_pred_ephrin_keys)
    real_ephrin_final = reorder_structure(real_ephrin_filt, ordered_real_ephrin_keys)
    
    # Unify chain_id and res_id for exact matrix alignment
    def unify_ids(nipah_atoms, ephrin_atoms):
        unique_ephrin = sorted(list(set(ephrin_atoms.res_id)))
        ephrin_map = {old: idx+1 for idx, old in enumerate(unique_ephrin)}
        ephrin_atoms.chain_id = np.full(len(ephrin_atoms), 'H')
        ephrin_atoms.res_id = np.array([ephrin_map[old] for old in ephrin_atoms.res_id])
        
        unique_nipah = sorted(list(set(nipah_atoms.res_id)))
        nipah_map = {old: idx+1 for idx, old in enumerate(unique_nipah)}
        nipah_atoms.chain_id = np.full(len(nipah_atoms), 'P')
        nipah_atoms.res_id = np.array([nipah_map[old] for old in nipah_atoms.res_id])
        
    unify_ids(pred_nipah_final, pred_ephrin_final)
    unify_ids(real_nipah_final, real_ephrin_final)
    
    # Concatenate host (Ephrin-B2) first, pathogen (Nipah G) second
    combined_pred = bs.concatenate([pred_ephrin_final, pred_nipah_final])
    combined_real = bs.concatenate([real_ephrin_final, real_nipah_final])
    
    host_res_count = len(ordered_pred_ephrin_keys)
    pathogen_res_count = len(ordered_pred_nipah_keys)
    
    print(f"Combined residue lengths: Ephrin-B2={host_res_count}, Nipah G={pathogen_res_count}")
    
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
        title="(c) Interface Precision (Nipah G-Ephrin-B2)"
    )
    
    # Save the output plot to the requested directory
    target_output_dir = Path("/mnt/mooo/yoosun/army/figure")
    target_output_dir.mkdir(parents=True, exist_ok=True)
    plot_output = target_output_dir / "figure2c_contact_map.png"
    fig.savefig(plot_output, dpi=600, bbox_inches='tight')
    print(f"Comparison plot saved to: {plot_output}")
    print(f"Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
