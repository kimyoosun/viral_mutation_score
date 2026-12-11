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


class ProteinTokenizer:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(f"{model_name}")
        self.amino_acid_tokens = [tok for tok in self.tokenizer.get_vocab().keys() if len(tok) == 1 and tok.isalpha()]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def tokenize_batch(self, batch: Sequence[Tuple[str, str]]):
        #convert a batch of sequences to tokenized inputs
        labels, sequences = zip(*batch) #assuming batch items are (label, strs)
        encodings = self.tokenizer(sequences, padding=True, return_tensors="pt")
        encodings = {k: v.to(self.device) for k, v in encodings.items()}
        
        return labels, sequences, encodings

class ProteinLanguageModel:
    def __init__(self, model_name, batch_size):
        
        #fetch model from HuggingFace
        model = AutoModelForMaskedLM.from_pretrained(f"{model_name}")
        self.tokenizer = ProteinTokenizer(model_name)
        model.eval()

        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model_name = model_name.split("/")[-1] # e.g. esm2_t33_650M_UR50D
    
    def tokenize_seqs(self, seqs: List[str]) -> torch.utils.data.DataLoader:
        """for a given list of sequences, create batched dataset
        """
        # generate sequence labels
        labels = [ 'seq' + str(i) for i in range(len(seqs)) ]

        #create batched dataset
        dataset = FastaBatchedDataset(labels, seqs)
        batches = dataset.get_batch_indices(self.batch_size, extra_toks_per_seq=1)

        dataloader = torch.utils.data.DataLoader(
            dataset, collate_fn=self.tokenizer.tokenize_batch,
            batch_sampler=batches
        )
        return dataloader

    def get_seq_probs(self, seqs: List[str]):
        #return sequence probabilities for list of seqs

        #load data from input sequences
        dataloader = self.tokenize_seqs(seqs)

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