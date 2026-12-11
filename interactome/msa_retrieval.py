import os
import json
import numpy as np
import re
from colabfold_utils import run_mmseqs2
from collections import Counter
from pathlib import Path
from utils import extract_sequence, prepare_sequences
from MSA_Pairformer.dataset import MSA
from pairformer_utils import get_paired_msa, get_unique_jobname

"""
Paired-unpaired MSA retrieval using MMSeqs2 accessing ColabFold's API.
Adapted from ColabFold's RossetaFold2 notebook and Pairformer with MMSeqs2 notebook example
"""

def get_msa(seqs, output_dir: Path, pair_mode="unpaired_paired", 
            neighbor_stitching=False, gene_distance=20, qid=30, cov=75, max_msa=2048) -> Path:

    # collapse homooligomeric sequences
    counts = Counter(seqs)
    u_seqs = list(counts.keys())
    u_nums = list(counts.values())

    # expand homooligomeric sequences
    first_seq = "".join(sum([[x]*n for x,n in zip(u_seqs,u_nums)],[]))
    msa = [first_seq]

    path = output_dir / "msa"
    os.makedirs(path, exist_ok=True)
    if pair_mode in ["paired","unpaired_paired"] and len(u_seqs) > 1:
        print("getting paired MSA")

        paired_msa_file = path / "paired_msa.a3m"
        #store MSA in the file
        get_paired_msa(
            u_seqs,
            paired_msa_file.as_posix(),
            genomic_distance=gene_distance if neighbor_stitching else None,  # This passes the user's selected distance
            min_identity=qid,
            min_coverage=cov
        )

        headers, sequences, n = [],[],-1
        for line in open(paired_msa_file, "r"):
            line = line.split("\n")[0]
            if len(line) > 0: #nonempty line that's not query seq
                if line.startswith(">"):
                    n += 1
                    if len(headers) < (n + 1):
                        headers.append([])
                        sequences.append([])
                    headers[n].append(line)
                else:
                    sequences[n].append(line)
                    xs = sequences[n]
                    xs = ["".join([x]*num) for x,num in zip(xs,u_nums)]
                    msa.append("".join(xs)) 
    
    if len(msa) < max_msa and (pair_mode in ["unpaired","unpaired_paired"] or len(u_seqs) == 1):
        print("getting unpaired MSA")
        sub_idx = []
        sub_msa = [] #list of individual MSAs for each chain, which will be stiched
        sub_msa_num = 0
        seq_lens = [len(seq) for seq in u_seqs]
        for n, seq in enumerate(u_seqs):
            sub_msa.append([])
            unpaired_msa_file = path / f"unpaired_msa_{n}.a3m"
            get_paired_msa(
                seq,
                unpaired_msa_file.as_posix(),
                genomic_distance=None,  # This passes the user's selected distance
                use_cache=True,
            )
            with open(unpaired_msa_file, "r") as f:
                for line in f:
                    if not line.startswith(">"):
                        xs = ['-'*l for l in seq_lens] #initialize with gapped seqs per chain
                        xs[n] = line.rstrip() #replace the gapped sequence with actual sequence for nth chain
                        xs = ['/'.join([x]*num) for x,num in zip(xs,u_nums)] #expand homooligomeric sequences in MSA
                        sub_msa[-1].append(''.join(xs)) #combine seqs for all chains
                        sub_msa_num += 1
            sub_idx.append(list(range(len(sub_msa[-1])))) #create indices per chain
        
        while len(msa) < max_msa and sub_msa_num > 0: #keep adding sequences per index across chains
            for n in range(len(sub_idx)): #for each chain, add one sequence and remove from index once added
                if len(sub_idx[n]) > 0: 
                    msa.append(sub_msa[n][sub_idx[n].pop(0)]) 
                    sub_msa_num -= 1
                if len(msa) == max_msa:
                    break
    
    final_msa_path = Path(f"{output_dir}/final_msa.a3m")
    with open(final_msa_path,"w") as handle:
        for n,sequence in enumerate(msa):
            handle.write(f">n{n}\n{sequence}\n")
    
    print(f"Final MSA saved to {final_msa_path}.")
    if not Path.exists(final_msa_path):
        raise FileNotFoundError(f"MSA not created at expected path: {final_msa_path}")
    return final_msa_path

def run_msa_analysis(struc, run_name: str, results_dir: Path, 
                     random_seed=42, max_msa_depth=512, pair_mode="unpaired_paired", 
                     neighbor_stitching=False, gene_distance=20, qid=15, cov=70, msa_results={}):
    """Store MSA for given structure and store MSA + statistics"""
    
    #extract sequence from structure
    filtered_struc, seqs, chain_starts = extract_sequence(struc)

    #prepare sequence and fetch break indices for MSA retrieval
    sequence = f"{seqs[0]}:{seqs[1]}"
    sequences, chain_breaks = prepare_sequences(sequence)

    #check if valid MSA mode:
    if pair_mode not in ["unpaired_paired", "paired", "unpaired"]:
        raise ValueError('Invalid MSA mode (--msa_mode). Must be one of ["unpaired_paired", "paired", "unpaired"]')
    if len(sequences) == 1:
        pair_mode = "unpaired"

    # Get paired-unpaired MSA 
    run_name = re.sub(r'\W+', '', run_name) #remove special characters
    output_dir = Path(get_unique_jobname(results_dir / run_name))
    os.makedirs(output_dir, exist_ok=True)
    msa_file = get_msa(
        seqs=sequences,
        output_dir=output_dir,
        pair_mode=pair_mode,
        neighbor_stitching=neighbor_stitching,
        gene_distance=gene_distance,
        qid=qid,
        cov=cov
    )

    """figure out the following: what is the hhfilter vs greedy sampling
    How to sample MSA to get balanced representation of host, pathogen, and joint?
    """
    np.random.seed(random_seed)
    msa_select_strategy = "greedy" #options: ['greedy', 'hhfilter']
    max_length = 10240 #default parameters in MSA-Pairformer docs

    #compute min query coverage for hhfilter based on sequence lengths (not sure if necessary)
    seq_lengths = [len(seq) for seq in sequences]
    # min_query_coverage = 0.8*min(seq_lengths)/sum(seq_lengths)

    #generate MSA using greedy select (hhfilter only returns few sequences, far below max depth)
    #in `dataset.py` -> `parse_a3m_file`, add the following line to remove chain separator: sequence = sequence.replace("/", "")
    msa_obj = MSA(
        msa_file_path=msa_file,
        max_seqs=max_msa_depth,
        max_length=max_length,
        diverse_select_method=msa_select_strategy, 
        # min_query_coverage=min_query_coverage,
        hhfilter_kwargs={"binary": "hhfilter"}
    )

    #retrieve stats on number of sequences aligned to host (chain1), pathogen (chain2), or both
    #msa_obj.seq_a for before MSA filtering, msa_obj.select_diverse_msa for after filtering
    for idx, seq_list in enumerate([msa_obj.seq_a, msa_obj.select_diverse_msa]):
        host_seqs, pathogen_seqs, joint_seqs = check_chain_alignment(seq_list, chain_breaks)
        print(f"Raw MSA stats\t\thost: {len(host_seqs)}, pathogen: {len(pathogen_seqs)}, joint: {len(joint_seqs)}")

        result_key = 'msa_results' if idx == 0 else 'diverse_msa_results'
        msa_results[result_key] = {
            'host_depth': len(host_seqs),
            'pathogen_depth': len(pathogen_seqs), 
            'joint_depth': len(joint_seqs)
        }
    msa_results['seqs'] = sequences
    msa_results['seq_lengths'] = seq_lengths
    msa_results['chain_breaks'] = chain_breaks
    msa_results['msa_select_strategy'] = msa_select_strategy
    msa_results['max_msa_depth'] = max_msa_depth
    msa_results['pair_mode'] = pair_mode
    msa_results['neighbor_stitching'] = neighbor_stitching
    msa_results['gene_distance'] = gene_distance
    msa_results['qid'] = qid
    msa_results['cov'] = cov

     #store MSA statistics 
    json_filename = output_dir / f'msa_{pair_mode}_{max_msa_depth}_{msa_select_strategy}.json'
    with open(json_filename, 'w') as f:
        json.dump(msa_results, f, indent=2)
    print(f"Saved MSA stats to {json_filename}")

    return msa_obj, msa_results, output_dir

def check_chain_alignment(seq_list, chain_break_indices):
    """check each MSA sequence to see if it belongs to host, pathogen, or both"""

    host_seqs = []
    pathogen_seqs = []
    joint_seqs = []

    for seq in seq_list:

        # paired MSA of two sequences should only have one break index
        assert(len(chain_break_indices) == 1)
        chain_break_idx = chain_break_indices[0]

        #fetch number of non-gap residues in each chain
        num_host_residues = np.sum(seq[:chain_break_idx] != "-")
        num_pathogen_residues = np.sum(seq[chain_break_idx + 1:] != "-")

        #increment appropriate counter based on which chain is aligned
        if num_host_residues > 0 and num_pathogen_residues == 0:
            host_seqs.append(seq)
        elif num_host_residues == 0 and num_pathogen_residues > 0:
            pathogen_seqs.append(seq)
        elif num_host_residues > 0 and num_pathogen_residues > 0:
            joint_seqs.append(seq)

    assert(len(host_seqs) + len(pathogen_seqs) + len(joint_seqs) == len(seq_list))

    return host_seqs, pathogen_seqs, joint_seqs

def depair_msa(results_dir: Path):
    json_files = [f for f in results_dir.iterdir() if f.is_file() and str(f).endswith(".json")]
    assert(len(json_files) == 1)
    json_file = json_files[0]

    paired_msa_path = results_dir / "final_msa.a3m"
    assert(paired_msa_path.exists())

    msa_summary = {}
    with open(json_file, 'r') as f:
        msa_summary = json.load(f)
    seq_lens = msa_summary["seq_lengths"]

    unpaired_msa_lines, n = [], -1
    headers, sequences, n = [],[],-1
    for line in open(paired_msa_path, "r"):
        line = line.split("\n")[0]
        if len(line) > 0: #nonempty line that's not query seq
            if line.startswith(">"):
                n += 1
                if len(headers) < (n + 1):
                    headers.append([])
                    sequences.append([])
                headers[n].append(line)
            else:
                sequences[n].append(line)

                if n == 0: #first line (query seq) should not be split
                    unpaired_msa_lines.append(line)
                else:
                    # clean MSA line by filtering out invalid/lowercase characters, then split by chain breaks to create unpaired MSA line per chain
                    seq = re.sub(r"[a-z]|\.|\*", "", line)

                    xs_0 = seq[:seq_lens[0]] + "-" * seq_lens[1]
                    xs_1 = "-" * seq_lens[0] + seq[seq_lens[0]:seq_lens[1] + seq_lens[0]]
                    
                    unpaired_msa_lines.append(xs_0)
                    unpaired_msa_lines.append(xs_1)

                    assert(len(xs_0) == len(xs_1) == len(unpaired_msa_lines[0])) #check that split lines are same length as query seq line

    decoupled_msa_path = results_dir / "decoupled_msa.a3m"
    with open(decoupled_msa_path, "w") as f:
        for n, line in enumerate(unpaired_msa_lines):
            f.write(f">n{n}\n{line}\n")
    print(f"Decoupled MSA written to {decoupled_msa_path}")
    return decoupled_msa_path, msa_summary
