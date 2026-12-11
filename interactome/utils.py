import os
import io
import importlib
from importlib.util import find_spec
import re
import subprocess
import sys
import warnings
from contextlib import redirect_stdout, redirect_stderr
import biotite.structure as bs

######Set up the `MSA_Pairformer` package before running analysis

def setup_environment():
    """Download MSA-Pairformer repo for dependencies"""

    # this part might not be needed
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    # Suppress progress bars and warnings
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.distributed.reduce_op.*")
    warnings.filterwarnings("ignore", category=UserWarning, message=".*HF_TOKEN.*")

    # Install MSA Pairformer (only if not already installed). To test, run `pip uninstall msa-pairformer`
    package_name = "MSA_Pairformer"
    spec = find_spec(package_name)
    if spec is not None:
        print(f"✓ {package_name} already installed.")
    else:
        print("Setting up MSA Pairformer...")
        package_path = os.path.abspath("../MSA_Pairformer") #located in parent directory as git submodule

        #check if git submodule is located in specified path
        if not os.path.exists(package_path):
            raise FileNotFoundError(f'Path to MSA Pairformer source directory not found in {package_path}')

        with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
            result = subprocess.run(
                ["pip", "install", "-e", package_path, "--no-deps"], #create editable flag such that changes to source are immediately reflected
                capture_output=True,
                text=True,
                check=False
            )
        if result.returncode != 0:
            print(f"✗ Installation failed: {result.stderr}")
        else:
            importlib.invalidate_caches()
            if package_path not in sys.path:
                sys.path.insert(0, package_path)
            print("✓ MSA Pairformer installed successfully")

######functions for processing AA sequences

def extract_sequence(structure: bs.AtomArray):
    """Extract sequences from a given structure"""

    #filter structure to include only canonical amino acids, remove non-canonical AAs such as ligands, heteroatoms
    filtered_struc = structure[bs.filter_canonical_amino_acids(structure)]
    sequences, chain_starts = bs.to_sequence(filtered_struc)

    #return sequences and chain starts
    return filtered_struc, sequences, chain_starts

def prepare_sequences(sequence, remove_duplicates = True):
    """
    Clean and prepare sequences from input string.

    Args:
        sequence: Raw sequence string, chains separated by ':'
        remove_duplicates: If True, removes duplicate sequences while preserving order

    Returns:
        Tuple of (cleaned sequences, chain break indices)
    """
    # Clean sequence
    sequence = sequence.upper()
    sequence = re.sub("[^A-Z:/()]", "", sequence)
    sequence = re.sub(r"\(", ":(", sequence)
    sequence = re.sub(r"\)", "):", sequence)
    sequence = re.sub(":+", ":", sequence)
    sequence = re.sub("/+", "/", sequence)
    sequence = re.sub("^[:/]+", "", sequence)
    sequence = re.sub("[:/]+$", "", sequence)

    # Split into individual sequences
    sequences = sequence.split(":")
    sequences = [seq for seq in sequences if seq]

    # Remove duplicates while preserving order
    if remove_duplicates and len(sequences) > 1:
        seen = set()
        unique_sequences = []

        for seq in sequences:
            if seq not in seen:
                seen.add(seq)
                unique_sequences.append(seq)

        if len(unique_sequences) < len(sequences):
            print(f"Note: Removed {len(sequences) - len(unique_sequences)} duplicate sequence(s)")

        sequences = unique_sequences

    # Calculate chain break indices for the final sequences
    chain_breaks = []
    position = 0
    for i, seq in enumerate(sequences[:-1]):  # All except last sequence
        position += len(seq)
        chain_breaks.append(position)

    return sequences, chain_breaks

def parse_struc_ids(s) -> dict:
    """Parse PDB and chain IDs of given interacting set of chains (e.g., 2ONK-A:C)"""
    pattern_pair = re.compile(r"([0-9][A-Za-z0-9]{3})-([A-Za-z0-9]+):([A-Za-z0-9]+)")

    #match defined PDB source regex pattern
    m = pattern_pair.fullmatch(s)
    if not m:
        raise ValueError(f"Invalid option (--pdb_id): {s!r} does not match expected PDB chain pair pattern (e.g., 2ONK-A:C)")

    #return matched patterns
    pdb_id, chain_host, chain_pathogen = m.group(1).upper(), m.group(2), m.group(3)

    return {
        'pdb_id': pdb_id,
        'chain_host': chain_host,
        'chain_pathogen': chain_pathogen
    }

if __name__ == "__main__":
    setup_environment()