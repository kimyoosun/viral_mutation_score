import sys
import os
import torch
from peft import LoraConfig, get_peft_model

repo_path = '/mnt/mooo/yoosun/army/viral-escape-plm'
sys.path.append(repo_path)
sys.path.append(os.path.join(repo_path, 'MSA_Pairformer'))

from MSA_Pairformer.model import MSAPairformer

device = torch.device('cuda:1')

print('Loading model...')
base_model = MSAPairformer.from_pretrained(device=device)

lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=['msa_to_values_and_gates.1', 'pairwise_repr_to_attn.1'],
    lora_dropout=0.1,
    bias='none',
)
lora_model = get_peft_model(base_model, lora_config)
lora_model.to(torch.bfloat16)
lora_model.train()

def test_mem(seq_len, depth):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    # Create mock inputs matching dataset.prepare_msa_masks output shapes
    msa_repr = torch.zeros((1, depth, seq_len, 28), dtype=torch.bfloat16, device=device)
    mask = torch.ones((1, seq_len), dtype=torch.bool, device=device)
    msa_mask = torch.ones((1, depth), dtype=torch.bool, device=device)
    full_mask = torch.ones((1, depth, seq_len), dtype=torch.bool, device=device)
    pairwise_mask = torch.ones((1, seq_len, seq_len), dtype=torch.bool, device=device)
    
    print(f'Testing seq_len={seq_len}, depth={depth}...')
    try:
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = lora_model(
                msa=msa_repr,
                mask=mask,
                msa_mask=msa_mask,
                full_mask=full_mask,
                pairwise_mask=pairwise_mask,
                return_contacts=False,
                query_only=True
            )
            logits = out['logits'][:, 0, :, :]
            # Simple loss to run backward
            loss = logits.sum()
            
        loss.backward()
        peak_mem = torch.cuda.max_memory_allocated(device=device) / (1024**3)
        print(f'Success! Peak VRAM: {peak_mem:.2f} GB')
        return True, peak_mem
    except Exception as e:
        print(f'Failed! Error: {type(e).__name__}: {e}')
        return False, None

sizes = [
    (256, 32),
    (256, 16),
    (192, 32),
    (192, 16),
    (128, 32),
    (128, 16),
    (64, 32)
]

for seq_len, depth in sizes:
    success, mem = test_mem(seq_len, depth)
    if success:
        print(f'--> Config {seq_len}x{depth} works with {mem:.2f} GB peak memory.')
