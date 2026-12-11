"""
Huggingface protein language model (pLM) for DMS analysis of viral escape.
This code computes sequence probabilities (likelihood) and embeddings (semantic change) using a given pLM.
"""

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
from data_processing.process_dms import *
from data_processing.fasta import FastaBatchedDataset
from data_processing.constants import *
    
from typing import List, Sequence, Tuple
import numpy as np
import math
import os
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
import argparse

"""TODO
Embedding computation: multiprocessing/parallelization (torch.multiprocessing)
Using logging module instead of print statements
"""

class PLMInstance:
    def __init__(self, model_name: str, batch_size: int):
        
        #generate model from HuggingFace
        model = AutoModelForMaskedLM.from_pretrained(f"{model_name}", local_files_only=False, trust_remote_code=True)
        model.eval()

        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model_name = model_name.replace("/", "_") # e.g. facebook_esm2_t33_650M_UR50D

        #generate tokenizer from HuggingFace
        if hasattr(model, "tokenizer") and model.tokenizer is not None:
            self.tokenizer = model.tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(f"{model_name}", local_files_only=False, trust_remote_code=True)
    
    def _batch_converter(self, batch: Sequence[Tuple[str, str]]):
        #convert a batch of sequences to tokenized inputs
        labels, sequences = zip(*batch) #assuming batch items are (label, strs)
        encodings = self.tokenizer(sequences, padding=True, return_tensors="pt")
        encodings = {k: v.to(self.device) for k, v in encodings.items()}
        
        return labels, sequences, encodings
    
    def _load_dataset(self, seqs: List[str]) -> torch.utils.data.DataLoader:
        """for a given list of sequences, create batched dataset
        """
        # generate sequence labels
        labels = [ 'seq' + str(i) for i in range(len(seqs)) ]

        #create batched dataset
        dataset = FastaBatchedDataset(labels, seqs)
        batches = dataset.get_batch_indices(self.batch_size, extra_toks_per_seq=1)

        dataloader = torch.utils.data.DataLoader(
            dataset, collate_fn=self._batch_converter,
            batch_sampler=batches
        )
        return dataloader

    def get_seq_probs(self, seqs: List[str]):
        #return sequence probabilities for list of seqs

        #load data from input sequences
        dataloader = self._load_dataset(seqs)

        #get logits for each batch and concatenate
        batch_logits = []
        with torch.no_grad():
            for (_, _, tokens) in dataloader:
                inputs = tokens["input_ids"].to(self.device, non_blocking=True)
                out = self.model(inputs, output_hidden_states=True)
                probs = F.log_softmax(out.logits, dim=-1)
                batch_logits.append(
                    probs.to("cpu").numpy()
                )
        logits = np.concatenate(batch_logits, axis=0)
        return logits

    def get_embeddings(self, seqs: List[str]) -> dict[str, np.ndarray]:

        #load data from input sequences
        dataloader = self._load_dataset(seqs)

        embedded_seqs = {}
        with torch.no_grad():
            for (labels, strs, tokens) in tqdm(dataloader, total=len(dataloader), desc="embedding batches", position=0):
                inputs = tokens['input_ids'].to(self.device, non_blocking=True)

                # output.hidden_states is a tuple (layer0, layer1, ..., final_layer)
                out = self.model(inputs, output_hidden_states=True)

                # output.hidden_states is a tuple (layer0, layer1, ..., final_layer)
                # use the last layer for per-residue embeddings
                last_layer = out.hidden_states[-1]   # shape: (batch_size, seq_len, hidden_dim)

                # store embeddings per sequence in batch
                for i, label in enumerate(labels):
                    seq_idx = int(label[3:]) #assuming label format is 'seq{N}', where N is index
                    seq = seqs[seq_idx] 
                    embedded_seqs[seq] = last_layer[i, 1 : len(seq) + 1].to("cpu").numpy()

        return embedded_seqs

    def get_semantics(self, base_seq: str,
                      min_pos = None, max_pos = None, prob_cutoff = 0., comb_batch = None):
        
        y_pred = self.get_seq_probs([base_seq]) # shape: (1, seq_len, vocab_size)
        y_pred = y_pred[0]
        
        #fetch list of tokens (residues) from tokenizer
        plm_tokens = [t for t in self.tokenizer.get_vocab().keys() if len(t) == 1 and t.isalpha()]

        if min_pos is None:
            min_pos = 0
        if max_pos is None:
            max_pos = len(base_seq) - 1
        
        #compute probabilities for each mutation per position in wildtype sequence
        #key takeway: using logit probabilities per token and position from model output to construct mutant sequence probabilities
        prob_seqs : dict[str, dict] = { base_seq: { 'word': None, 'pos': None } } #map of probable sequences that meet cutoff
        seq_prob = {}
        for i in range(min_pos, max_pos + 1):
            for token in plm_tokens:
                if token == base_seq[i]: #already the same token
                    continue
                
                #off by one indexing due to <cls> token at pos 0
                log_prob = y_pred[i + 1, self.tokenizer.convert_tokens_to_ids(token)]
                exp_prob = np.exp(log_prob)
                # prob = y_pred[i + 1, word2idx[token]]**10 #TODO: not sure why raise to 10
                mutant_seq = base_seq[:i] + token + base_seq[i + 1:] #mutatated sequence
                seq_prob[mutant_seq] = log_prob

                if exp_prob >= prob_cutoff:
                    prob_seqs[mutant_seq] = {'word': token, 'pos': i} #store seq and pos of mutation

        #sort all mutant sequences
        seqs = [ str(seq) for seq in sorted(seq_prob.keys()) ] 
        base_embedding = self.get_embeddings([base_seq])[base_seq]

        if comb_batch is None:
            comb_batch = len(seqs)
        n_batches = math.ceil(float(len(seqs)) / comb_batch)

        sem_change = {}
        for batchi in range(n_batches):
            print(f"Computing semantic change for batch {batchi + 1} / {n_batches}...")
            
            # calculate start and end indices for current batch
            start = batchi * comb_batch
            end = (batchi + 1) * comb_batch

             #exclude base seq from batch
            seq_batch = [s for s in seqs[start:end] if s != base_seq]

            #fetch embeddings and compute semantic change
            seq_embeddings = self.get_embeddings(seq_batch)
            seq_keys = list(seq_embeddings.keys())
            emb_matrix = np.stack([emb for emb in seq_embeddings.values()])

            #numpy can broadcast base_embedding across all seqs to match shape of matrix
            emb_diff = np.abs(emb_matrix - base_embedding).sum(axis=(1, 2)) #sum across sequence AND embedding dimension
            
            #update dictionary with sequence semantic change
            sem_change.update(dict(zip(seq_keys, emb_diff)))
        
        # prob_seq: probable mutant sequences that make cutoff
        # seq_prob: sequence probabilities
        # sem_change: semantic change per mutant sequence
        return prob_seqs, seq_prob, sem_change
    
    def write_results(self, escape_seqs: dict, run_name: str, 
                      base_seq: str, prob_seqs: dict, seq_prob: dict, sem_change: dict, 
                      output_dir: str):
        """write results to output directory"""

        #originally seq_prob, possibly cause KeyError if we access seq that didn't make cutoff
        seqs = [ str(seq) for seq in sorted(prob_seqs.keys()) ]

        print(f"Writing results to {output_dir}...")
        results = []
        result_path = f"dms_{run_name}_{self.model_name}.txt"
        for seq in seqs:
            if seq == base_seq:
                continue

            pos = prob_seqs[seq]['pos']
            wt = base_seq[pos]
            mut = prob_seqs[seq]['word']
            prob = seq_prob[seq]
            sem_change_val = sem_change[seq]
            is_viable = seq in escape_seqs
            is_escape = ((seq in escape_seqs) and 
                            (sum([m['significant'] for m in escape_seqs[seq]]) > 0)) #escapes at least one antibody
            
            result = dict(
                pos=pos, wt=wt, mut=mut, prob=prob, 
                sem_change=sem_change_val, is_viable=is_viable, 
                is_escape=is_escape
            )
            results.append(result)
        
        result_df = pd.DataFrame(results)
        result_df.to_csv(os.path.join(output_dir, result_path), sep="\t", index=False)
        print(f"Results written to {result_path} in output directory")
        return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DMS analysis with ESM2")
    parser.add_argument('-d', '--dataset', type=str, required=True, help='Dataset name')
    parser.add_argument('-mo', '--model', type=str, required=True, help='HuggingFace model name')
    parser.add_argument('-cb', '--comb_batch', type=int, default=500, help='Number of sequences to combine for embedding computation')

    args = parser.parse_args()
    dataset_name = args.dataset
    model_name = args.model
    comb_batch = args.comb_batch

    wt_seq, escape_seqs, run_name = None, None, None

    dataset_dict = {
        "doud2018": (load_doud2018, "flu_h1"),
        "lee2019": (load_lee2019, "flu_h3"),
        "dingens2019": (load_dingens2019, "hiv"),
        "baum2020": (load_baum2020, "cov2"),
        "greaney2020": (load_greaney2020, "cov2rbd")
    }

    if dataset_name in dataset_dict:
        data_func, run_name = dataset_dict[dataset_name]
        wt_seq, escape_seqs = data_func()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    wt_seq = str(wt_seq).upper() #convert to string and uppercase
    
    plm_instance = PLMInstance(
        model_name=model_name,
        batch_size=256, #batch size for processing sequences
    )
    
    prob_seqs, seq_prob, sem_change = plm_instance.get_semantics(
        base_seq=wt_seq,
        comb_batch=comb_batch
    )

    output_dir = os.path.join(OUTPUT_DIR, plm_instance.model_name)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    plm_instance.write_results(
        escape_seqs=escape_seqs,
        run_name=run_name,
        base_seq=wt_seq,
        prob_seqs=prob_seqs,
        seq_prob=seq_prob,
        sem_change=sem_change,
        output_dir=output_dir
    )