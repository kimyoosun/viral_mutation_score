import os
import sys
import glob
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
    cif_path = "/mnt/mooo/yoosun/army/viral-escape-plm/result/gt_pdb_structure/6M0J.cif"
    output_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/result/contact_map_result")
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading real structure (6M0J)...")
    cif_file = pdbx.CIFFile.read(cif_path)
    real_structure = pdbx.get_structure(cif_file, model=1)
    # real: Chain E is RBD (Pathogen), Chain A is ACE2 (Host)
    real_rbd = real_structure[real_structure.chain_id == 'E']
    real_ace2 = real_structure[real_structure.chain_id == 'A']
    
    pred_dir = "/mnt/mooo/yoosun/army/viral-escape-plm/result/colabfold_pdb_structure"
    pred_files = glob.glob(os.path.join(pred_dir, "sars_dda7d_0_*.pdb"))
    pred_files.sort()
    
    for pred_path in pred_files:
        name = os.path.basename(pred_path).replace(".pdb", "")
        print(f"\nProcessing predicted structure {name}...")
        
        pred_structure = pdb.PDBFile.read(pred_path).get_structure(model=1)
        # pred: Chain A is RBD (Pathogen), Chain B is ACE2 (Host)
        pred_rbd = pred_structure[pred_structure.chain_id == 'A']
        pred_ace2 = pred_structure[pred_structure.chain_id == 'B']
        
        # Alignments
        p_seq, p_res = get_sequence_from_structure(pred_rbd)
        r_seq, r_res = get_sequence_from_structure(real_rbd)
        rbd_mapping = get_alignment_mapping(p_seq, p_res, r_seq, r_res)
        
        ph_seq, ph_res = get_sequence_from_structure(pred_ace2)
        rh_seq, rh_res = get_sequence_from_structure(real_ace2)
        ace2_mapping = get_alignment_mapping(ph_seq, ph_res, rh_seq, rh_res)
        
        # Filter
        pred_rbd_filt = filter_atoms_by_keys(pred_rbd, set(rbd_mapping.keys()))
        real_rbd_filt = filter_atoms_by_keys(real_rbd, set(rbd_mapping.values()))
        
        pred_ace2_filt = filter_atoms_by_keys(pred_ace2, set(ace2_mapping.keys()))
        real_ace2_filt = filter_atoms_by_keys(real_ace2, set(ace2_mapping.values()))
        
        # Re-order
        ordered_pred_rbd_keys = [k for k in p_res if k in rbd_mapping]
        ordered_real_rbd_keys = [rbd_mapping[k] for k in ordered_pred_rbd_keys]
        
        ordered_pred_ace2_keys = [k for k in ph_res if k in ace2_mapping]
        ordered_real_ace2_keys = [ace2_mapping[k] for k in ordered_pred_ace2_keys]
        
        pred_rbd_final = reorder_structure(pred_rbd_filt, ordered_pred_rbd_keys)
        real_rbd_final = reorder_structure(real_rbd_filt, ordered_real_rbd_keys)
        
        pred_ace2_final = reorder_structure(pred_ace2_filt, ordered_pred_ace2_keys)
        real_ace2_final = reorder_structure(real_ace2_filt, ordered_real_ace2_keys)
        
        # Unify IDs
        def unify_ids(rbd_atoms, ace2_atoms):
            unique_ace2 = sorted(list(set(ace2_atoms.res_id)))
            ace2_map = {old: idx+1 for idx, old in enumerate(unique_ace2)}
            ace2_atoms.chain_id = np.full(len(ace2_atoms), 'H')
            ace2_atoms.res_id = np.array([ace2_map[old] for old in ace2_atoms.res_id])
            
            unique_rbd = sorted(list(set(rbd_atoms.res_id)))
            rbd_map = {old: idx+1 for idx, old in enumerate(unique_rbd)}
            rbd_atoms.chain_id = np.full(len(rbd_atoms), 'P')
            rbd_atoms.res_id = np.array([rbd_map[old] for old in rbd_atoms.res_id])
            
        unify_ids(pred_rbd_final, pred_ace2_final)
        unify_ids(real_rbd_final, real_ace2_final)
        
        combined_pred = bs.concatenate([pred_ace2_final, pred_rbd_final])
        combined_real = bs.concatenate([real_ace2_final, real_rbd_final])
        
        host_res_count = len(ordered_pred_ace2_keys)
        
        pred_contacts = compute_contacts(combined_pred, distance_threshold=8.0)
        real_contacts = compute_contacts(combined_real, distance_threshold=8.0)
        
        chain_breaks = [host_res_count]
        fig, precision = plot_complex_contact_map(
            pred_contacts=pred_contacts,
            true_contacts=real_contacts,
            breaks=chain_breaks,
            title=f"SARS-CoV-2 RBD - ACE2: {name} vs Real 6M0J"
        )
        
        plot_output = output_dir / f"{name}_vs_real_contact.png"
        fig.savefig(plot_output, dpi=150)
        plt.close(fig)
        print(f"  Comparison plot saved to: {plot_output}")
        print(f"  Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
