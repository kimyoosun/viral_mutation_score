import torch
import biotite.structure.io.pdbx as pdbx
import biotite.structure as bs
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from biotite.structure import get_residue_starts, get_residue_masks
from pathlib import Path
from typing import List, Tuple, Optional, Dict, NamedTuple, Union, Callable
from scipy.spatial.distance import pdist, squareform
from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import MSA, prepare_msa_masks, aa2tok_d
import sys

def extend(a, b, c, L, A, D):
    """
    input:  3 coords (a,b,c), (L)ength, (A)ngle, and (D)ihedral
    output: 4th coord
    """

    def normalize(x):
        return x / np.linalg.norm(x, ord=2, axis=-1, keepdims=True)

    bc = normalize(b - c) #normalized b - c
    n = normalize(np.cross(b - a, bc)) #normalized cross product of b-a, b-c -> normal vector
    m = [bc, np.cross(n, bc), n]
    d = [L * np.cos(A), L * np.sin(A) * np.cos(D), -L * np.sin(A) * np.sin(D)]
    return c + sum([m * d for m, d in zip(m, d)])

def sigmoid(x, midpoint=8.0, steepness=1.0):
    """Convert distance to probability via sigmoid"""
    return 1 / (1 + np.exp(steepness * (x - midpoint)))

def load_pair_structure(
    test_pair: dict,
    data_dir: Path,
):
    pdb_id = test_pair['pdb_id']
    chain_host = test_pair['chain_host']
    chain_pathogen = test_pair['chain_pathogen']

    cif_path = data_dir / f"{pdb_id}.cif"
    cif_file = pdbx.CIFFile.read(cif_path)

    # Get the structure as an AtomArrayStack
    # For a single model structure, use model=1 to get one AtomArray which contains all residues
    structure = pdbx.get_structure(cif_file, model=1)

    #filter only for host and pathogen chains
    chain_host_atoms = structure[structure.chain_id == chain_host] 
    chain_pathogen_atoms = structure[structure.chain_id == chain_pathogen]

    #ensures the structure is ordered by host and pathogen chains, which is important for sequence extraction and contact map calculation
    structure = bs.concatenate([chain_host_atoms, chain_pathogen_atoms])

    #check for chain filtering done correctly
    unique_chains = list(np.unique(structure.chain_id))
    assert chain_host in unique_chains and chain_pathogen in unique_chains and len(unique_chains) == 2

    return structure

def compute_contacts(structure, distance_threshold: float = 8.0):

    #create a binary mask for non-hetero atoms that are important for contact calculation
    mask = ~structure.hetero
    struc = structure[mask]

    residue_starts = get_residue_starts(struc)
    residue_masks = get_residue_masks(struc, residue_starts)

    all_residues = []
    complete_residues = []
    N_list, CA_list, C_list = [], [], []

    for rm in residue_masks:
        chain_id = struc.chain_id[rm][0]
        res_id = struc.res_id[rm][0]
        all_residues.append((chain_id, res_id)) #record all residues even with missing backbone atoms

        atom_names = set(struc.atom_name[rm])
        if {"N", "CA", "C"}.issubset(atom_names): #only add residue ID if all three backbone atoms present
            complete_residues.append((chain_id, res_id))

            N_list.append(struc.coord[rm & (struc.atom_name == "N")][0])
            CA_list.append(struc.coord[rm & (struc.atom_name == "CA")][0])
            C_list.append(struc.coord[rm & (struc.atom_name == "C")][0])

    total_length = len(all_residues)
    contacts = np.full((total_length, total_length), 0, dtype=float)

    #list of coordinates for each backbone atom per complete residue
    N = np.asarray(N_list)
    CA = np.asarray(CA_list)
    C = np.asarray(C_list)

    #compute Cbeta coordinates for complete residues
    Cbeta = extend(C, N, CA, 1.522, 1.927, -2.143)
    dist_complete = squareform(pdist(Cbeta))
    # contacts_complete = sigmoid(dist_complete, midpoint=distance_threshold, steepness=0.5)
    contacts_complete = (dist_complete < distance_threshold).astype(float)

    #fetch indices of complete residues 
    residue_to_idx = {key: i for i, key in enumerate(all_residues)}
    complete_indices = np.array([residue_to_idx[key] for key in complete_residues])

    #place computed contacts into the full contact map at correct indices, leaving 0 for residue pairs with missing backbone atoms
    ix = np.ix_(complete_indices, complete_indices)
    contacts[ix] = contacts_complete
    return contacts

def plot_contact_map(
    contacts: np.ndarray,
    breaks: List[int],
    title: str = "Contact Map",
    figsize: tuple = (8, 8)
):
    """Plots contact map with chain boundaries
    """
    L = contacts.shape[0]

    # Create plot
    fig, ax = plt.subplots(figsize=figsize)

    # Plot contacts as blue dots
    contact_threshold = 0.5
    contact_indices = np.where(contacts > contact_threshold)
    ax.scatter(contact_indices[1], contact_indices[0], c='#30468a', s=10, edgecolors='none')

    # Add chain boundary lines
    for b in breaks:
        ax.axhline(y=b, color='black', linestyle='--', linewidth=1.5)
        ax.axvline(x=b, color='black', linestyle='--', linewidth=1.5)

    # Aesthetics
    ax.set_xlim(0, L)
    ax.set_ylim(L, 0) # Flip Y to match standard matrix orientation
    ax.set_aspect('equal')
    ax.set_title(f"{title}\nGround Truth Contact Map", fontsize=14)

    plt.tight_layout()
    return fig


def plot_complex_contact_map(
    pred_contacts: np.ndarray,
    true_contacts: np.ndarray,
    breaks: List[int],
    title: str = "Model Contact Prediction",
    figsize: tuple = (8, 8)
):
    """
    Plots a contact map comparing predicted vs ground truth interface contacts.
    Computes Precision @ K (P@K) for inter-chain contacts.
    """
    L = pred_contacts.shape[0]
    sequence_sep = 12
    
    # 1. Create a mask for inter-chain (interface) contacts
    # We identify which chain each residue index belongs to
    chain_labels = np.zeros(L)
    for b in breaks:
        chain_labels[b:] += 1 #increment chain label after break
        
    # Inter-chain mask: True where residue i and j are on different chains
    inter_mask = chain_labels[:, None] != chain_labels[None, :]
    # Only look at the upper triangle to avoid double counting
    # upper_tri = np.triu(np.ones((L, L), dtype=bool), k=1)
    lower_tri = np.tril(np.ones((L, L), dtype=bool), k=-sequence_sep)
    interface_indices = np.where(inter_mask & lower_tri)
    
    # 2. Extract interface ground truth and predictions
    true_interface = true_contacts[interface_indices]
    pred_interface = pred_contacts[interface_indices]
    
    # K is the number of ground truth interface contacts
    K_int = int(np.sum(true_interface > 0.5))
    if K_int > 0:
        # 3. Compute P@K
        # Get indices of top K predicted scores in the interface
        top_k_idx = np.argsort(pred_interface)[-K_int:]
        tp_mask = true_interface[top_k_idx] > 0.5
        precision_at_k = np.sum(tp_mask) / K_int
    else:
        precision_at_k = 0

    # Create plot
    fig, ax = plt.subplots(figsize=figsize)

    # Upper triangle for all predictions
    all_pred_threshold = 0.1
    upper_tri = np.triu(np.ones((L, L), dtype=bool), k=sequence_sep)
    upper_indices = np.where((pred_contacts > all_pred_threshold) & upper_tri)
    ax.scatter(upper_indices[1], upper_indices[0], c='black', s=1, alpha=0.15, marker='.', label='All predictions')
    
    # Plot Ground Truth (Light Grey) - All of them
    # gt_coords = np.where((true_contacts > 0.5) & upper_tri)
    gt_coords = np.where((true_contacts > 0.5) & lower_tri)
    ax.scatter(gt_coords[1], gt_coords[0], c='lightgrey', s=10, label='Ground truth', alpha=0.6)

    # Plot Global Top-K Predictions (True Positives vs False Positives)
    all_lower_indices = np.where(lower_tri)
    all_pred_vals = pred_contacts[all_lower_indices]
    K_total = int(np.sum((true_contacts > 0.5) & lower_tri))

    #fetching the top K predictions in the lower triangle and determining if they are TP or FP
    top_k_global_idx = np.argsort(all_pred_vals)[-K_total:]
    tk_rows = all_lower_indices[0][top_k_global_idx]
    tk_cols = all_lower_indices[1][top_k_global_idx]
    is_tp = true_contacts[tk_rows, tk_cols] > 0.5
    
    # Blue for TP, Red for FP
    colors = ['#30468a' if val else '#cc4746' for val in is_tp]
    ax.scatter(tk_cols, tk_rows, c=colors, s=12, edgecolors='none')

    # Add chain boundary lines
    for b in breaks:
        ax.axhline(y=b, color='black', linestyle='--', linewidth=1.5)
        ax.axvline(x=b, color='black', linestyle='--', linewidth=1.5)

    # Aesthetics
    ax.set_xlim(0, L)
    ax.set_ylim(L, 0) # Flip Y to match standard matrix orientation
    ax.set_aspect('equal')
    ax.set_title(f"{title}\nInterface P@K: {precision_at_k:.2f} (K={K_int})", fontsize=14)
    
    # Custom Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Ground truth', markerfacecolor='lightgrey', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='True positives', markerfacecolor='#30468a', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='False positives', markerfacecolor='#cc4746', markersize=8)
    ]
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3)

    plt.tight_layout()
    return fig, precision_at_k

def predict_contacts(model: MSAPairformer, 
                       msa_obj: MSA,
                       chain_breaks,
                       device: torch.device, 
                       output_dir: Path,
                       title: str = "MSA Pairformer Contact Map",
                       filename: str = "predicted_contact_map",
                       eval_struc = None):
    """Predict contacts from input MSA. Plot and compute contact map precision if ground truth structure provided.
    """
    #tokenize MSA and apply MSA masks for inference (removing <pad> tokens)
    msa_tokenized_t = msa_obj.diverse_tokenized_msa
    msa_onehot_t = torch.nn.functional.one_hot(msa_tokenized_t, num_classes=len(aa2tok_d)).unsqueeze(0).float().to(device)
    mask, msa_mask, full_mask, pairwise_mask = prepare_msa_masks(
        msa_obj.diverse_tokenized_msa.unsqueeze(0))
    mask, msa_mask, full_mask, pairwise_mask = mask.to(device), msa_mask.to(device), full_mask.to(device), pairwise_mask.to(device)

    #generate Cb contacts
    chain_break_indices = [chain_breaks] #dim: (batch_size, num_breaks). Since one MSA = one batch (refer `msa_onehot_t` shape), wrap `breaks` as one element list.
    with torch.no_grad():
        with torch.amp.autocast(dtype=torch.bfloat16, device_type=device.type):
            res = model.predict_confind_contacts(
                msa=msa_onehot_t.to(torch.bfloat16),
                mask=mask,
                msa_mask=msa_mask,
                full_mask=full_mask,
                pairwise_mask=pairwise_mask,
                complex_chain_break_indices=chain_break_indices,
                return_seq_weights=True,
            )
    
    predicted_contacts = res["predicted_confind_contacts"][0].float().cpu().numpy()
    np.savez_compressed(output_dir / f"{filename}.npz", contacts=predicted_contacts, breaks=chain_breaks)

    #compute ground truth contacts if structure is provided
    precision = None
    if eval_struc is not None:
        ground_truth_contacts = compute_contacts(eval_struc)
        np.savez_compressed(output_dir / "ground_truth_contacts.npz", contacts=ground_truth_contacts, breaks=chain_breaks)

        fig, precision = plot_complex_contact_map(
            pred_contacts=predicted_contacts,
            true_contacts=ground_truth_contacts,
            breaks=chain_breaks,
            title=title
        )
        fig.savefig(output_dir / f"{filename}.png")

    return predicted_contacts, precision