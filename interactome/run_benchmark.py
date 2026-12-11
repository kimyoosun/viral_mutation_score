import argparse
import os
import pandas as pd
import re
from pathlib import Path
from run_analysis import run_analysis
from utils import parse_struc_ids

def parse_res_list(s):
    """Parses strings like '[1, 3-5, 10]' into [1, 3, 4, 5, 10]"""
    if s == 'nan' or not s or s == '[]':
        return []
    s = str(s).strip('[]')
    res = []
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            # Handle ranges (e.g., 120-122) and negative numbers (e.g., -1)
            m = re.match(r'(-?\d+)-(-?\d+)', part)
            if m:
                res.extend(range(int(m.group(1)), int(m.group(2)) + 1))
            else:
                try: res.append(int(part))
                except ValueError: pass
        else:
            try: res.append(int(part))
            except ValueError: pass
    return sorted(list(set(res)))

def fetch_host_pathogen_pairs(pdb_df):
    """Retrieves host-pathogen interaction information from dataframe, including PDB and chain IDs"""
    host_pathogen_pairs = []
    for pair_id, row in pdb_df.iterrows():

        #fetch PDB sources
        sources = str(row['PDBSources']).split(";")
        main_source = sources[0].strip() #take the first source of chain pairs only

        #fetch interface annotations
        host_ires = parse_res_list(row['PDB_IresA'])
        pathogen_ires = parse_res_list(row['PDB_IresB'])

        hp_pair = parse_struc_ids(main_source)

        #add additional metadata from the viral-pathogen PDB benchmark
        hp_pair['pair_id'] = pair_id
        hp_pair['host_uniprot'] = row['UniProtA']
        hp_pair['pathogen_uniprot'] = row['UniProtB']
        hp_pair['host_ires'] = host_ires
        hp_pair['pathogen_ires'] = pathogen_ires
        hp_pair['all_pdb_sources'] = sources

        host_pathogen_pairs.append(hp_pair)

    #number of pairs should match number of rows in dataframe
    assert(len(host_pathogen_pairs) == len(pdb_df)) 
    return host_pathogen_pairs


def run_benchmark(
        pair_index: int,
        pdb_dir: Path,
        csv_path: Path,
        results_dir = Path('results')):
    
    #load PDB dataframe and create dir for storing PDB files
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)
    pdb_df = pd.read_csv(csv_path)
    pdb_dir.mkdir(exist_ok=True)

    test_pair = fetch_host_pathogen_pairs(pdb_df)[pair_index]

    run_analysis(
        test_pair=test_pair,
        max_msa_depth=512,
        pair_mode="unpaired_paired",
        msa_only=True,
        neighbor_stitching=False, #cross species interactions don't lie in genomic neighborhoods, so stitching doesn't apply
        qid=15,
        cov=70,
        random_seed=42,
        pdb_dir=pdb_dir,
        results_dir=results_dir,
        run_prefix=f"hptest_{pair_index}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
            prog='Host-pathogen contact analyzer',
            description='Benchmarks MSA-Pairformer against known protein-protein interactions with PDB structures through contact prediction'
            )
    
    parser.add_argument('--pair_index', type=int, required=True, default=None, help='index of host-pathogen entry from benchmark to analyze') #ex. 330 for 1AK4
    parser.add_argument('--csv_path', type=Path, required=False, default=Path('benchmark_data/host_pathogen_pdb.csv', help='path to .csv file containing host-pathogen interactions'))
    parser.add_argument('--pdb_dir', type=Path, required=False, default=Path("pdb_raw"), help='path to store host-pathogen PDB files')
    parser.add_argument('--results_dir', type=Path, required=False, default=Path("results"), help='path to store MSAs for downstream analysis')

    args = parser.parse_args()

    pair_index, csv_path, pdb_dir, results_dir = args.pair_index, args.csv_path, args.pdb_dir, args.results_dir

    run_benchmark(
        pair_index=pair_index,
        pdb_dir=pdb_dir,
        csv_path=csv_path,
        results_dir=results_dir
    )