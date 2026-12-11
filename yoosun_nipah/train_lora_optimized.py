import os
import sys

# Prepend hhsuite bin to PATH so that hhfilter can be found by dataset.py
os.environ["PATH"] = "/mnt/mooo/yoosun/army/MSA_Pairformer/hhsuite/bin:" + os.environ.get("PATH", "")

import re
import random
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from glob import glob

# Add repository paths to python search path
repo_path = "/mnt/mooo/yoosun/army/viral-escape-plm"
sys.path.append(repo_path)
sys.path.append(os.path.join(repo_path, "MSA_Pairformer"))

from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import MSADataset, CollateAFBatch, aa2tok_d, prepare_inputs_bf16

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def main():
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # -----------------------------
    # 0. Configuration
    # -----------------------------
    msa_root = "/mnt/mooo/yoosun/army/MSA_Pairformer/msa_BFVD"
    save_directory = "/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/fine_tuned_msa_lora_optimized"
    os.makedirs(save_directory, exist_ok=True)
    
    max_seq_len = 192
    max_depth = 32
    
    max_optimizer_steps = 1500
    accumulation_steps = 16
    max_batch_steps = max_optimizer_steps * accumulation_steps  # 48,000 batches
    
    val_interval = 800  # Evaluate validation loss every 800 batches (~50 optimizer steps)
    val_batches = 50
    
    # -----------------------------
    # 1. Collect and Split MSA Files
    # -----------------------------
    print("Collecting A3M files from BFVD dataset...")
    all_files = glob(f"{msa_root}/**/*.a3m", recursive=True)
    all_files.sort()
    print(f"Total files found: {len(all_files)}")
    
    # Shuffle files
    random.shuffle(all_files)
    
    # Slice first 60,000 files to speed up dataset initialization and save memory
    selected_files = all_files[:60000]
    train_files = selected_files[:50000]
    val_files = selected_files[50000:]
    
    print(f"Using {len(train_files)} files for training, {len(val_files)} files for validation.")
    
    # -----------------------------
    # 2. Instantiate Datasets and DataLoaders
    # -----------------------------
    train_dataset = MSADataset(msa_paths=train_files, max_seq_length=max_seq_len, max_msa_depth=max_depth)
    val_dataset = MSADataset(msa_paths=val_files, max_seq_length=max_seq_len, max_msa_depth=max_depth)
    
    train_collate = CollateAFBatch(max_seq_length=max_seq_len, max_seq_depth=max_depth, min_seq_depth=4, mask_prob=0, mutate_pssm=False, query_only=True)
    val_collate = CollateAFBatch(max_seq_length=max_seq_len, max_seq_depth=max_depth, min_seq_depth=4, mask_prob=0, mutate_pssm=False, query_only=True)
    
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=4, collate_fn=train_collate, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=val_collate, pin_memory=True)
    
    # -----------------------------
    # 3. Initialize Model and LoRA Config (Freezing lm_head)
    # -----------------------------
    print("Initializing base model...")
    base_model = MSAPairformer.from_pretrained(device=device)
    
    # Target modules exclude lm_head.dense and modules with dropout naming conflict like to_out.1
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["msa_to_values_and_gates.1", "pairwise_repr_to_attn.1"],
        lora_dropout=0.1,
        bias="none",
    )
    
    print("Injecting LoRA adapters...")
    lora_model = get_peft_model(base_model, lora_config)
    lora_model.to(torch.bfloat16)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in lora_model.parameters())
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / all_params:.4f}%)")
    
    # -----------------------------
    # 4. Optimizer and Scheduler Setup
    # -----------------------------
    lr = 5e-4
    weight_decay = 0.01
    optimizer = AdamW(lora_model.parameters(), lr=lr, weight_decay=weight_decay)
    
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=150, 
        num_training_steps=max_optimizer_steps
    )
    
    # -----------------------------
    # 5. Training Loop Functions
    # -----------------------------
    MASK_TOKEN_IDX = aa2tok_d.get("<mask Kensington>", 27) # vocab has <mask_idx> at 27
    print(f"Using Mask Token Index: {MASK_TOKEN_IDX}")
    
    def train_step(batch, batch_idx):
        lora_model.train()
        
        # 1) Inputs
        msa_repr, mask, msa_mask, full_mask, pairwise_mask, _ = prepare_inputs_bf16(batch, device)
        labels = batch["msas"][:, 0, :].to(device).clone()
        
        # 2) Masking Logic
        valid_token = (labels >= 0) & (labels < 26) 
        rand_mask = (torch.rand_like(labels.float()) < 0.15) & valid_token
        
        if rand_mask.sum() == 0:
            valid_indices = torch.where(valid_token)[1]
            if len(valid_indices) > 0:
                rand_idx = valid_indices[torch.randint(0, len(valid_indices), (1,))]
                rand_mask[:, rand_idx] = True
                
        masked_positions = rand_mask
        
        # 3) Apply Mask to Input
        msa_repr[:, 0, :, :][masked_positions] = 0.0
        msa_repr[:, 0, :, :][masked_positions, MASK_TOKEN_IDX] = 1.0
        
        # 4) Forward
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = lora_model(
                msa=msa_repr,
                mask=mask,
                msa_mask=msa_mask,
                full_mask=full_mask,
                pairwise_mask=pairwise_mask,
                return_contacts=False,
                query_only=True
            )
            
            logits = out["logits"][:, 0, :, :]
            pred = logits[masked_positions]
            true = labels[masked_positions]
            
            valid_label_mask = (true >= 0) & (true < logits.size(-1))
            pred = pred[valid_label_mask]
            true = true[valid_label_mask]
            
            if true.numel() == 0:
                return 0.0
                
            loss = F.cross_entropy(pred.float(), true.long())
            loss = loss / accumulation_steps
            
        # 5) Backward
        loss.backward()
        
        # 6) Optimizer Step
        if (batch_idx + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(lora_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
        return loss.item() * accumulation_steps
        
    def val_step(batch):
        lora_model.eval()
        with torch.no_grad():
            msa_repr, mask, msa_mask, full_mask, pairwise_mask, _ = prepare_inputs_bf16(batch, device)
            labels = batch["msas"][:, 0, :].to(device)
            
            valid_token = (labels >= 0) & (labels < 26)
            rand_mask = (torch.rand_like(labels.float()) < 0.15) & valid_token
            masked_positions = rand_mask
            
            msa_repr[:, 0, :, :][masked_positions] = 0.0
            msa_repr[:, 0, :, :][masked_positions, MASK_TOKEN_IDX] = 1.0
            
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = lora_model(
                    msa=msa_repr,
                    mask=mask,
                    msa_mask=msa_mask,
                    full_mask=full_mask,
                    pairwise_mask=pairwise_mask,
                    return_contacts=False,
                    query_only=True
                )
                
            logits = out["logits"][:, 0, :, :]
            pred = logits[masked_positions]
            true = labels[masked_positions]
            
            valid_label_mask = (true >= 0) & (true < logits.size(-1))
            pred = pred[valid_label_mask]
            true = true[valid_label_mask]
            
            if true.numel() == 0:
                return None
                
            loss = F.cross_entropy(pred.float(), true.long())
            
        return loss.item()
        
    # -----------------------------
    # 6. Start Training
    # -----------------------------
    print("Starting training loop...")
    train_losses = []
    val_losses = []
    val_steps = []
    
    val_iter = iter(val_loader)
    
    start_time = time.time()
    valid_batch_idx = 0
    for batch in train_loader:
        if batch is None:
            continue
        if valid_batch_idx >= max_batch_steps:
            break
            
        # Perform training step
        loss = train_step(batch, valid_batch_idx)
        if loss != 0.0:
            train_losses.append(loss)
            
        # Logging & Stats
        optimizer_step = (valid_batch_idx + 1) // accumulation_steps
        if (valid_batch_idx + 1) % accumulation_steps == 0:
            elapsed = time.time() - start_time
            steps_per_sec = optimizer_step / elapsed if elapsed > 0 else 0
            eta = (max_optimizer_steps - optimizer_step) / steps_per_sec if steps_per_sec > 0 else 0
            
            if optimizer_step % 10 == 0 or optimizer_step == 1:
                print(f"Step {optimizer_step}/{max_optimizer_steps} | Batch {valid_batch_idx+1}/{max_batch_steps} | Train Loss: {loss:.4f} | Speed: {steps_per_sec:.2f} step/s | ETA: {eta/3600:.2f}h")
                
        # Perform validation step
        if valid_batch_idx % val_interval == 0 and valid_batch_idx > 0:
            temp_val_losses = []
            for _ in range(val_batches):
                try:
                    v_batch = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    v_batch = next(val_iter)
                    
                if v_batch is not None:
                    v_loss = val_step(v_batch)
                    if v_loss is not None:
                        temp_val_losses.append(v_loss)
                        
            if len(temp_val_losses) > 0:
                avg_val_loss = sum(temp_val_losses) / len(temp_val_losses)
                val_losses.append(avg_val_loss)
                val_steps.append(optimizer_step)
                print(f"--> Validation at step {optimizer_step}: Average Loss = {avg_val_loss:.4f}")
                
        # Save checkpoints periodically
        if (valid_batch_idx + 1) % (1000 * accumulation_steps) == 0:
            chk_dir = os.path.join(save_directory, f"checkpoint_step_{optimizer_step}")
            lora_model.save_pretrained(chk_dir)
            print(f"Checkpoint saved to: {chk_dir}")
            
        valid_batch_idx += 1
            
    # Save final model
    print("Saving final optimized LoRA model...")
    lora_model.save_pretrained(save_directory)
    print("Model saved successfully!")
    
    # Save training history
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_steps": val_steps
    }
    history_file = os.path.join(save_directory, "training_history.json")
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_file}")
    print(f"Training finished! Total time: {(time.time() - start_time)/3600:.2f} hours")

if __name__ == "__main__":
    main()
