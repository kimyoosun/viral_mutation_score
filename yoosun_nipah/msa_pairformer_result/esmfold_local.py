import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import biotite.structure as bs
import biotite.structure.io.pdb as pdb
from pathlib import Path
from transformers import AutoTokenizer, EsmForProteinFolding

# Append paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../interactome')))
try:
    from contacts import compute_contacts, plot_complex_contact_map
except ImportError:
    sys.path.append(os.path.abspath('../../interactome'))
    from contacts import compute_contacts, plot_complex_contact_map

def main():
    # Sequences
    seq_host = "IVLEPIYWNSSNSKFLPGQGLVLYPQIGDKLDIICPKVDVGQYEYYKVYMVDKDQADRCTIKKENTPLLNCAKPDQDIKFTIKFQEFSPNLWGLEFQKNKDYYIISTSNGSLEGLDNQEGGVCQTRAMKILMKVGHH"
    seq_pathogen = "ICLQKTSNQILKPKLISYTLGQSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCTH"
    
    # We use a 30-Glycine linker
    linker_len = 30
    combined_seq = seq_host + "G" * linker_len + seq_pathogen
    
    print(f"Host length: {len(seq_host)}")
    print(f"Pathogen length: {len(seq_pathogen)}")
    print(f"Combined sequence length (including {linker_len}G linker): {len(combined_seq)}")
    
    output_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/msa_pairformer_result/result")
    os.makedirs(output_dir, exist_ok=True)
    pdb_output = output_dir / "predicted_esmfold_local.pdb"
    
    print("Loading ESMFold tokenizer and model...")
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", torch_dtype=torch.bfloat16)
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    print("Running folding prediction (inference)...")
    tokenized_input = tokenizer([combined_seq], return_tensors="pt", add_special_tokens=False)["input_ids"]
    tokenized_input = tokenized_input.to(device)
    
    with torch.no_grad():
        output = model(tokenized_input)
        
    # Convert output tensors from bfloat16 to float32 to prevent NumPy conversion errors
    print("Converting output tensors to float32...")
    for k, v in output.items():
        if isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16:
            output[k] = v.to(torch.float32)
            
    # Get the PDB string
    print("Extracting PDB string...")
    pdb_string = model.output_to_pdb(output)[0]
    
    with open(pdb_output, "w") as f:
        f.write(pdb_string)
    print(f"Structure saved to: {pdb_output}")
    
    # Post-processing: remove the linker residues from the PDB structure
    print("Parsing PDB structure...")
    structure = pdb.PDBFile.read(pdb_output).get_structure(model=1)
    
    # Filter out the linker residues (residue IDs from 138 to 137 + linker_len)
    linker_start_res = len(seq_host) + 1
    linker_end_res = len(seq_host) + linker_len
    
    print(f"Filtering out linker residues (IDs {linker_start_res} to {linker_end_res})...")
    host_atoms = structure[structure.res_id < linker_start_res].copy()
    pathogen_atoms = structure[structure.res_id > linker_end_res].copy()
    
    # Match chain IDs: host -> 'B' (matching 2VSM), pathogen -> 'A' (matching 2VSM)
    host_atoms.chain_id[:] = 'B'
    pathogen_atoms.chain_id[:] = 'A'
    
    # Renumber pathogen residues to start from 1
    pathogen_atoms.res_id = pathogen_atoms.res_id - linker_end_res
    
    print(f"Processed Host Atoms: {len(host_atoms)}, Pathogen Atoms: {len(pathogen_atoms)}")
    combined_predicted = bs.concatenate([host_atoms, pathogen_atoms])
    
    # Compute contacts
    print("Computing contacts...")
    pred_contacts = compute_contacts(combined_predicted, distance_threshold=8.0)
    
    # Load real 2VSM structure
    print("Loading real 2VSM structure...")
    import biotite.structure.io.pdbx as pdbx
    real_cif_path = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/2VSM.cif")
    real_cif = pdbx.CIFFile.read(real_cif_path)
    real_structure = pdbx.get_structure(real_cif, model=1)
    
    # In real structure, Chain B is Host, Chain A is Pathogen
    real_host_atoms = real_structure[real_structure.chain_id == 'B']
    real_pathogen_atoms = real_structure[real_structure.chain_id == 'A']
    combined_real = bs.concatenate([real_host_atoms, real_pathogen_atoms])
    real_contacts = compute_contacts(combined_real, distance_threshold=8.0)
    
    # Calculate breaks
    chain_breaks = [len(seq_host)]
    
    print("Plotting comparison contact map...")
    fig, precision = plot_complex_contact_map(
        pred_contacts=pred_contacts,
        true_contacts=real_contacts,
        breaks=chain_breaks,
        title="ESMFold Local Prediction vs 2VSM"
    )
    
    plot_output = output_dir / "esmfold_vs_real_contact.png"
    fig.savefig(plot_output, dpi=150)
    print(f"Comparison plot saved to: {plot_output}")
    print(f"Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
