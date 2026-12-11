import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import one_hot
from torch.amp import autocast

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "MSA_Pairformer"))
sys.path.insert(0, os.path.join(REPO_ROOT, "interactome"))

from MSA_Pairformer.model import MSAPairformer
from MSA_Pairformer.dataset import aa2tok_d, prepare_msa_masks, MSA

STANDARD_AAS = [
    "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"
]


def main():
    parser = argparse.ArgumentParser(
        description="Remote MSA-Pairformer Fitness & Contact Map Inference on mooo4090"
    )
    parser.add_argument("--msa_path", type=str, default=None, help="Path to input .a3m MSA file")
    parser.add_argument("--sequence", type=str, default=None, help="Raw amino acid sequence (if no MSA file provided)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store scores.csv and contact_map.npy")
    parser.add_argument("--max_positions", type=int, default=10, help="Number of positions for masked marginal scan (0 = full scan)")
    parser.add_argument("--max_seqs", type=int, default=64, help="Max MSA depth for GPU inference")
    parser.add_argument("--pos_offset", type=int, default=0, help="Residue numbering offset")
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA fine-tuned weights")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. If sequence is given without msa_path, fetch MSA via ColabFold MMseqs2 API
    if not args.msa_path or not os.path.exists(args.msa_path):
        if not args.sequence:
            print("LOG: Error - Neither valid --msa_path nor --sequence was provided.", flush=True)
            sys.exit(1)
        print("LOG: Querying ColabFold MMseqs2 API on mooo4090 for MSA...", flush=True)
        print("PROGRESS:5", flush=True)
        from pairformer_utils import get_paired_msa
        args.msa_path = os.path.join(args.output_dir, "input_msa.a3m")
        clean_seq = args.sequence.strip().replace("*", "").replace(" ", "").replace("\n", "")
        get_paired_msa(clean_seq, args.msa_path, use_cache=True)
        print(f"LOG: MSA retrieved and saved to {args.msa_path}", flush=True)

    print(f"LOG: Loading MSA from {os.path.basename(args.msa_path)}...", flush=True)
    print("PROGRESS:10", flush=True)

    msa_obj = MSA(
        msa_file_path=args.msa_path,
        max_seqs=args.max_seqs,
        max_length=10240,
        diverse_select_method="none",
        hhfilter_kwargs={"binary": "hhfilter"},
    )

    tokenized_msa_t = msa_obj.diverse_tokenized_msa[: args.max_seqs].clone()
    wt_seq = "".join(msa_obj.select_diverse_msa[0])
    seq_len = tokenized_msa_t.shape[1]
    actual_depth = tokenized_msa_t.shape[0]
    print(f"LOG: MSA loaded (depth={actual_depth} seqs, length={seq_len} aa)", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"LOG: Loading MSA-Pairformer on {gpu_name} ({device})...", flush=True)
    print("PROGRESS:20", flush=True)

    model = MSAPairformer.from_pretrained(device=device)
    if args.use_lora:
        from peft import PeftModel
        lora_dir = os.path.join(REPO_ROOT, "yoosun_nipah", "fine_tuned_msa_lora_optimized")
        if os.path.exists(lora_dir):
            print("LOG: Applying LoRA fine-tuned adapter weights...", flush=True)
            model = PeftModel.from_pretrained(model, lora_dir)
    model = model.to(device).to(torch.bfloat16)
    model.eval()

    mask, msa_mask, full_mask, pairwise_mask = [
        x.to(device) for x in prepare_msa_masks(tokenized_msa_t.unsqueeze(0))
    ]
    n_tokens = len(aa2tok_d)

    # 2. Unmasked forward pass -> Contact Map + Base Logits
    print("LOG: Running unmasked forward pass for Contact Map & base logits...", flush=True)
    print("PROGRESS:35", flush=True)
    with torch.no_grad(), autocast(dtype=torch.bfloat16, device_type="cuda"):
        msa_oh = one_hot(tokenized_msa_t, num_classes=n_tokens).bfloat16().unsqueeze(0).to(device)
        unmasked_out = model(
            msa=msa_oh,
            return_seq_weights=False,
            return_contacts=True,
            query_only=True,
            mask=mask,
            msa_mask=msa_mask,
            full_mask=full_mask,
            pairwise_mask=pairwise_mask,
        )
        contact_map = unmasked_out["predicted_cb_contacts"][0].float().cpu().numpy()
        base_log_probs = torch.log_softmax(unmasked_out["logits"][0, 0].float(), dim=-1).cpu().numpy()

    cmap_path = os.path.join(args.output_dir, "contact_map.npy")
    np.save(cmap_path, contact_map)
    print(f"LOG: Contact Map ({contact_map.shape[0]}x{contact_map.shape[1]}) saved to contact_map.npy", flush=True)
    print("PROGRESS:50", flush=True)

    # 3. Masked marginal pass for mutation fitness scores
    valid_positions = [i for i in range(seq_len) if wt_seq[i] in STANDARD_AAS]
    if args.max_positions and args.max_positions > 0 and args.max_positions < len(valid_positions):
        # Compute non-local max contact prob per valid position to prioritize high-contact interface sites
        high_contact_pos = []
        low_contact_pos = []
        for idx in valid_positions:
            row = contact_map[idx]
            diag_mask = np.abs(np.arange(len(row)) - idx) > 8
            max_c = float(np.max(row[diag_mask])) if np.any(diag_mask) else 0.0
            if max_c > 0.12:
                high_contact_pos.append((idx, max_c))
            else:
                low_contact_pos.append((idx, max_c))

        high_contact_pos.sort(key=lambda x: x[1], reverse=True)
        low_contact_pos.sort(key=lambda x: x[1], reverse=True)

        n_high = max(1, int(round(args.max_positions * 0.8)))
        n_low = max(1, args.max_positions - n_high)
        chosen_high = [p[0] for p in high_contact_pos[:n_high]]
        chosen_low = [p[0] for p in low_contact_pos[:n_low]]
        masked_positions = sorted(list(set(chosen_high + chosen_low)))
        print(
            f"LOG: Fast Test Mode - Scanning {len(masked_positions)} positions ({len(chosen_high)} interface + {len(chosen_low)} non-interface)...",
            flush=True,
        )
    else:
        masked_positions = valid_positions
        print(f"LOG: Running Full Masked Scan on all {len(masked_positions)} positions...", flush=True)

    token_probs_matrix = base_log_probs.copy()
    total_masked = len(masked_positions)

    for step_idx, pos_idx in enumerate(masked_positions):
        tok_masked = tokenized_msa_t.clone()
        tok_masked[0, pos_idx] = aa2tok_d["<mask>"]
        with torch.no_grad(), autocast(dtype=torch.bfloat16, device_type="cuda"):
            msa_masked_oh = one_hot(tok_masked, num_classes=n_tokens).bfloat16().unsqueeze(0).to(device)
            out = model(
                msa=msa_masked_oh,
                return_seq_weights=False,
                return_contacts=False,
                query_only=True,
                mask=mask,
                msa_mask=msa_mask,
                full_mask=full_mask,
                pairwise_mask=pairwise_mask,
            )
            pos_log_probs = torch.log_softmax(out["logits"][0, 0, pos_idx].float(), dim=-1).cpu().numpy()
            token_probs_matrix[pos_idx] = pos_log_probs

        pct = 50 + int(((step_idx + 1) / max(1, total_masked)) * 45)
        print(f"PROGRESS:{pct}", flush=True)

    # 4. Build scores.csv (Log-Likelihood Ratio: log P(mut) - log P(wt))
    results = []
    for pos_idx in valid_positions:
        wt_aa = wt_seq[pos_idx]
        wt_tok = aa2tok_d[wt_aa]
        wt_score = float(token_probs_matrix[pos_idx, wt_tok])
        display_pos = pos_idx + 1 + args.pos_offset
        for mut_aa in STANDARD_AAS:
            if mut_aa == wt_aa:
                continue
            mut_tok = aa2tok_d[mut_aa]
            mut_score = float(token_probs_matrix[pos_idx, mut_tok])
            llr_score = mut_score - wt_score
            results.append({
                "Position": display_pos,
                "WildType": wt_aa,
                "Mutation": mut_aa,
                "Mutant_Name": f"{wt_aa}{display_pos}{mut_aa}",
                "Score": round(llr_score, 6),
            })

    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, "scores.csv")
    df.to_csv(csv_path, index=False)
    print(f"LOG: Fitness scores ({len(df)} mutations) saved to scores.csv", flush=True)
    print("PROGRESS:100", flush=True)
    print("LOG: Remote inference on mooo4090 completed!", flush=True)


if __name__ == "__main__":
    main()
