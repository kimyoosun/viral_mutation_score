import os
import sys
import requests
import numpy as np
import matplotlib.pyplot as plt
import biotite.structure as bs
import biotite.structure.io.pdb as pdb
from pathlib import Path

# Set up paths to import from interactome
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../interactome')))
try:
    from contacts import compute_contacts, plot_complex_contact_map
except ImportError:
    sys.path.append(os.path.abspath('../../interactome'))
    from contacts import compute_contacts, plot_complex_contact_map

def main():
    # Sequences from 2VSM
    seq_host = "IVLEPIYWNSSNSKFLPGQGLVLYPQIGDKLDIICPKVDVGQYEYYKVYMVDKDQADRCTIKKENTPLLNCAKPDQDIKFTIKFQEFSPNLWGLEFQKNKDYYIISTSNGSLEGLDNQEGGVCQTRAMKILMKVGHH"
    seq_pathogen = "ICLQKTSNQILKPKLISYTLGQSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCTH"

    complex_query = f"{seq_host}:{seq_pathogen}"
    output_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/msa_pairformer_result/result")
    os.makedirs(output_dir, exist_ok=True)
    pdb_output = output_dir / "predicted_esmfold.pdb"

    print("Submitting sequences to ESMFold API...")
    url = "https://api.esmatlas.com/fold/v1/sequence"
    
    try:
        response = requests.post(url, data=complex_query, headers={"Content-Type": "text/plain"}, timeout=180)
    except Exception as e:
        print(f"Network error calling ESMFold API: {e}")
        sys.exit(1)

    if response.status_code != 200:
        print(f"Error calling ESMFold API: {response.status_code}")
        print(response.text)
        sys.exit(1)

    print("ESMFold API returned structure successfully!")
    with open(pdb_output, "w") as f:
        f.write(response.text)
    print(f"Predicted structure saved to: {pdb_output}")

    # Load predicted structure
    print("Loading predicted structure...")
    structure = pdb.PDBFile.read(pdb_output).get_structure(model=1)

    # In ESMFold predicted PDB, first chain is 'A' (Host) and second chain is 'B' (Pathogen)
    chain_host_id = 'A'
    chain_pathogen_id = 'B'

    host_atoms = structure[structure.chain_id == chain_host_id]
    pathogen_atoms = structure[structure.chain_id == chain_pathogen_id]

    print(f"Predicted Host Atoms: {len(host_atoms)}, Pathogen Atoms: {len(pathogen_atoms)}")
    combined_predicted = bs.concatenate([host_atoms, pathogen_atoms])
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
    filtered_host = host_atoms[bs.filter_canonical_amino_acids(host_atoms)]
    host_res_count = len(np.unique(filtered_host.res_id))
    chain_breaks = [host_res_count]

    print(f"Residue count for break: {host_res_count}")
    print("Plotting comparison contact map...")
    fig, precision = plot_complex_contact_map(
        pred_contacts=pred_contacts,
        true_contacts=real_contacts,
        breaks=chain_breaks,
        title="ESMFold Contact Prediction vs 2VSM"
    )

    plot_output = output_dir / "esmfold_vs_real_contact.png"
    fig.savefig(plot_output, dpi=150)
    print(f"Comparison plot saved to: {plot_output}")
    print(f"Interface Precision @ K: {precision:.4f}")

if __name__ == "__main__":
    main()
