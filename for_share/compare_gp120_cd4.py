import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import biotite.structure as bs
import biotite.structure.io.pdb as pdb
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
        print("Usage: python compare_gp120_cd4.py <path_to_predicted_pdb>")
        sys.exit(1)
        
    pred_path = sys.argv[1]
    
    # Ground truth 1GC1.pdb is located in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    gt_path = os.path.join(script_dir, "1GC1.pdb")
    
    if not os.path.exists(gt_path):
        print(f"Error: Ground truth file 1GC1.pdb not found in {script_dir}")
        sys.exit(1)
        
    # Save the output plot next to the predicted PDB file
    pred_dir = os.path.dirname(os.path.abspath(pred_path))
    output_dir = Path(pred_dir)
    
    print(f"Loading predicted structure from {pred_path}...")
    pred_structure = pdb.PDBFile.read(pred_path).get_structure(model=1)
    pred_chains = sorted(list(set(pred_structure.chain_id)))
    print(f"Predicted structure chains: {pred_chains}")
    
    print(f"Loading ground truth structure 1GC1 from {gt_path}...")
    real_structure = pdb.PDBFile.read(gt_path).get_structure(model=1)
    
    # Ground truth: Chain G is gp120, Chain C is CD4
    real_gp120 = real_structure[real_structure.chain_id == 'G']
    real_cd4 = real_structure[real_structure.chain_id == 'C']
    
    r_gp120_seq, r_gp120_res = get_sequence_from_structure(real_gp120)
    r_cd4_seq, r_cd4_res = get_sequence_from_structure(real_cd4)
    
    # Identify which predicted chain is gp120 and which is CD4 by sequence alignment
    best_gp120_chain = None
    best_gp120_score = -999999
    best_gp120_mapping = None
    best_gp120_p_res = None
    
    best_cd4_chain = None
    best_cd4_score = -999999
    best_cd4_mapping = None
    best_cd4_p_res = None
    
    for c in pred_chains:
        pred_chain_atoms = pred_structure[pred_structure.chain_id == c]
        p_seq, p_res = get_sequence_from_structure(pred_chain_atoms)
        if len(p_seq) == 0:
            continue
            
        # Align to gp120
        s_pred = seq.ProteinSequence(p_seq)
        s_gp120 = seq.ProteinSequence(r_gp120_seq)
        matrix = align.SubstitutionMatrix.std_protein_matrix()
        gp120_align = align.align_optimal(s_pred, s_gp120, matrix, gap_penalty=-10)[0]
        gp120_score = gp120_align.score
        
        # Align to CD4
        s_cd4 = seq.ProteinSequence(r_cd4_seq)
        cd4_align = align.align_optimal(s_pred, s_cd4, matrix, gap_penalty=-10)[0]
        cd4_score = cd4_align.score
        
        print(f"Chain {c} (length {len(p_seq)}): gp120 align score = {gp120_score}, CD4 align score = {cd4_score}")
        
        # We assign to whichever has the higher score
        if gp120_score > cd4_score:
            if gp120_score > best_gp120_score:
                best_gp120_score = gp120_score
                best_gp120_chain = c
                best_gp120_p_res = p_res
        else:
            if cd4_score > best_cd4_score:
                best_cd4_score = cd4_score
                best_cd4_chain = c
                best_cd4_p_res = p_res
                
    if not best_gp120_chain or not best_cd4_chain or best_gp120_chain == best_cd4_chain:
        print("Error: Could not uniquely identify gp120 and CD4 chains in prediction.")
        sys.exit(1)
        
    print(f"Identified gp120 as Chain {best_gp120_chain} (alignment score: {best_gp120_score})")
    print(f"Identified CD4 as Chain {best_cd4_chain} (alignment score: {best_cd4_score})")
    
    pred_gp120 = pred_structure[pred_structure.chain_id == best_gp120_chain]
    pred_cd4 = pred_structure[pred_structure.chain_id == best_cd4_chain]
    
    p_gp120_seq, _ = get_sequence_from_structure(pred_gp120)
    p_cd4_seq, _ = get_sequence_from_structure(pred_cd4)
    
    gp120_mapping = get_alignment_mapping(p_gp120_seq, best_gp120_p_res, r_gp120_seq, r_gp120_res)
    cd4_mapping = get_alignment_mapping(p_cd4_seq, best_cd4_p_res, r_cd4_seq, r_cd4_res)
    
    print(f"Mapped gp120 residues: {len(gp120_mapping)} / {len(best_gp120_p_res)} (pred) & {len(r_gp120_res)} (real)")
    print(f"Mapped CD4 residues: {len(cd4_mapping)} / {len(best_cd4_p_res)} (pred) & {len(r_cd4_res)} (real)")
    
    # Filter both structures to only keep aligned residues
    pred_gp120_filt = filter_atoms_by_keys(pred_gp120, set(gp120_mapping.keys()))
    real_gp120_filt = filter_atoms_by_keys(real_gp120, set(gp120_mapping.values()))
    
    pred_cd4_filt = filter_atoms_by_keys(pred_cd4, set(cd4_mapping.keys()))
    real_cd4_filt = filter_atoms_by_keys(real_cd4, set(cd4_mapping.values()))
    
    # Re-order structures to ensure matched residue alignment order
    ordered_pred_gp120_keys = [k for k in best_gp120_p_res if k in gp120_mapping]
    ordered_real_gp120_keys = [gp120_mapping[k] for k in ordered_pred_gp120_keys]
    
    ordered_pred_cd4_keys = [k for k in best_cd4_p_res if k in cd4_mapping]
    ordered_real_cd4_keys = [cd4_mapping[k] for k in ordered_pred_cd4_keys]
    
    pred_gp120_final = reorder_structure(pred_gp120_filt, ordered_pred_gp120_keys)
    real_gp120_final = reorder_structure(real_gp120_filt, ordered_real_gp120_keys)
    
    pred_cd4_final = reorder_structure(pred_cd4_filt, ordered_pred_cd4_keys)
    real_cd4_final = reorder_structure(real_cd4_filt, ordered_real_cd4_keys)
    
    # Unify chain_id and res_id for exact matrix alignment
    def unify_ids(gp120_atoms, cd4_atoms):
        unique_cd4 = sorted(list(set(cd4_atoms.res_id)))
        cd4_map = {old: idx+1 for idx, old in enumerate(unique_cd4)}
        cd4_atoms.chain_id = np.full(len(cd4_atoms), 'H')
        cd4_atoms.res_id = np.array([cd4_map[old] for old in cd4_atoms.res_id])
        
        unique_gp120 = sorted(list(set(gp120_atoms.res_id)))
        gp120_map = {old: idx+1 for idx, old in enumerate(unique_gp120)}
        gp120_atoms.chain_id = np.full(len(gp120_atoms), 'P')
        gp120_atoms.res_id = np.array([gp120_map[old] for old in gp120_atoms.res_id])
        
    unify_ids(pred_gp120_final, pred_cd4_final)
    unify_ids(real_gp120_final, real_cd4_final)
    
    # Concatenate host (CD4) first, pathogen (gp120) second
    combined_pred = bs.concatenate([pred_cd4_final, pred_gp120_final])
    combined_real = bs.concatenate([real_cd4_final, real_gp120_final])
    
    host_res_count = len(ordered_pred_cd4_keys)
    pathogen_res_count = len(ordered_pred_gp120_keys)
    
    print(f"Combined residue lengths: CD4={host_res_count}, gp120={pathogen_res_count}")
    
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
        title="(b) Interface Precision (HIV-1 gp120-CD4)"
    )
    
    # Save the output plot to the requested directory
    target_output_dir = Path("/mnt/mooo/yoosun/army/figure")
    target_output_dir.mkdir(parents=True, exist_ok=True)
    plot_output = target_output_dir / "figure2b_contact_map.png"
    fig.savefig(plot_output, dpi=600, bbox_inches='tight')
    print(f"Comparison plot saved to: {plot_output}")
    print(f"Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
