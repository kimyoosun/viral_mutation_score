import argparse
import re
import os
import platform
import os
import sys
import io
import warnings
import torch
import pandas as pd
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from biotite.database import rcsb
from contacts import load_pair_structure, predict_contacts
from msa_retrieval import run_msa_analysis
from MSA_Pairformer.model import MSAPairformer
from utils import parse_struc_ids

def load_model():
    """Instantiate MSA-Pairformer model"""

    #fetch torch device
    device = torch.device(
        'cuda:0' if torch.cuda.is_available() else
        'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device.type}")

    #load MSA Pairformer model
    model = None
    with warnings.catch_warnings(): # Suppress HuggingFace warnings during model loading
        warnings.filterwarnings("ignore")
        # Optionally capture stdout/stderr if the model loading is still too verbose
        with io.StringIO() as buf, redirect_stderr(buf):
            model = MSAPairformer.from_pretrained(device=device).to(torch.bfloat16)
    print("✓ Model loaded successfully!")
    return model, device

def run_analysis(
        test_pair: dict,
        max_msa_depth=512,
        pair_mode="unpaired_paired",
        msa_only=False,
        neighbor_stitching=False,
        gene_distance=20,
        qid=15,
        cov=70,
        random_seed=42,
        pdb_dir=Path("pdb_raw"),
        results_dir=Path("results"),
        run_prefix="user"
):
    #download structure
    print('Downloading PDB file')
    pdb_file_path = rcsb.fetch(test_pair['pdb_id'], 'cif', target_path=pdb_dir)

    #load structure from PDB file
    print('Loading structure from downloaded PDB file...')
    test_structure = load_pair_structure(test_pair, pdb_dir)

    #given a structure, fetch the MSA and its statistics
    print('Retrieving MSA...')
    run_name = f"{run_prefix}_{test_pair['pdb_id']}_{test_pair['chain_host']}_{test_pair['chain_pathogen']}"
    msa_obj, msa_results, output_dir = run_msa_analysis(
        struc=test_structure, 
        run_name=run_name, 
        results_dir=results_dir,
        random_seed=random_seed,
        max_msa_depth=max_msa_depth,
        pair_mode=pair_mode,
        neighbor_stitching=neighbor_stitching,
        gene_distance=gene_distance,
        qid=qid,
        cov=cov,
        msa_results=test_pair)
    
    #don't run contact analysis
    if msa_only: 
        sys.exit(0)

    #instantiate MSA-Pairformer
    pairformer, device = load_model()

    #run contact benchmark against ground truth structure
    print(output_dir)
    print('Running contact predictions...')
    test_id = f"{test_pair['pdb_id']}-{test_pair['chain_host']}:{test_pair['chain_pathogen']}"
    contact_results, precision = predict_contacts(
        model=pairformer,
        msa_obj=msa_obj,
        chain_breaks=msa_results['chain_breaks'],
        eval_struc=test_structure,
        device=device,
        output_dir=output_dir,
        filename="hp_pairformer_contact",
        title=f"MSA Pairformer HP {test_id}"
    )

    print(f"Contact map results stored in {output_dir}!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
                    prog='Host-pathogen contact analyzer',
                    description='Benchmarks MSA-Pairformer against known protein-protein interactions with PDB structures through contact prediction'
                    )
    
    parser.add_argument('--pdb_id', type=str, required=True, help='PDB + chain IDs of single set of interacting chains to be analyzed (e.g., 2ONK-A:C)')
    parser.add_argument('--max_msa_depth', type=int, required=False, default=512, help='maximum MSA depth to be filtered and used for model inference')
    parser.add_argument('--pair_mode', type=str, required=False, default="unpaired_paired", help='MSA pair mode, one of ["unpaired_paired", "paired", "unpaired"]')
    parser.add_argument('--random_seed', type=int, required=False, default=42, help='random seed for reproducibility')
    parser.add_argument('--neighbor_stitching', type=bool, required=False, default=False, help='whether to use neighborhood proximity (gene distance) as MSA filter')
    parser.add_argument('--gene_distance', type=int, required=False, default=20, help='gene distance threshold for neighborhood proximity')
    parser.add_argument('--qid', type=int, required=False, default=15, help='min sequence identity with query')
    parser.add_argument('--cov', type=int, required=False, default=70, help='min query coverage percentage')
    parser.add_argument('--pdb_dir', type=Path, required=False, default=Path("pdb_raw"), help='path to store host-pathogen PDB files')
    parser.add_argument('--results_dir', type=Path, required=False, default=Path("results"), help='path to store MSAs for downstream analysis')
    parser.add_argument('--msa_only', type=bool, required=False, default=False, help='fetch only MSAs and skip contact analysis')
    args = parser.parse_args()

    #fetch file paths and params
    pdb_id, max_msa_depth, pair_mode, random_seed, pdb_dir, results_dir, msa_only = \
        args.pdb_id, args.max_msa_depth, args.pair_mode, args.random_seed, args.pdb_dir, args.results_dir, args.msa_only
    
    #fetch MSA-specific params
    neighbor_stitching, gene_distance, qid, cov = args.neighbor_stitching, args.gene_distance, args.qid, args.cov

    #fetch PDB chain pair information from user input
    test_pair = parse_struc_ids(args.pdb_id)

    #run MSA + contact analysis for given test chain pair
    run_analysis(
        test_pair=test_pair,
        max_msa_depth=max_msa_depth,
        pair_mode=pair_mode,
        msa_only=msa_only,
        neighbor_stitching=neighbor_stitching,
        gene_distance=gene_distance,
        qid=qid,
        cov=cov,
        random_seed=random_seed,
        pdb_dir=pdb_dir,
        results_dir=results_dir,
        run_prefix="user",
    )

    #TODO: focus on the sars-cov-2 and human receptor pair (how does alphafold multimer perform well despite lacking MSA depth?)
    #TODO: running 1) fitness against viral MSA and 2) finetuning pipeline?
    #TODO: if reproducing the unpaired mode recreates the MSA pairformer's results, then support storing both unpaired-paired and paired modes 

    #python run_analysis.py --pdb_id='2ONK-A:C' --msa_only=True --neighbor_stitching=True --gene_distance=1 --pair_mode="paired" --qid=30 --cov=75
    #python run_analysis.py --pdb_id='2ONK-A:C' --neighbor_stitching=True --gene_distance=1 --pair_mode="paired" --qid=30 --cov=75