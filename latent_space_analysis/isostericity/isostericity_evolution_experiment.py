import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import argparse

from RNAcoder.constants import PDB_MAPPING, ribosome_alignment_pdb_ids
                
current_dir = Path(os.path.dirname(os.path.abspath(__file__)))

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute cosine similarity between RNAcoder embeddings of aligned base pairs from different organisms."
    )
    p.add_argument("--embeddings_dir", type=Path, required=True,
    help="Root directory for base pair RNAcoder embeddings.")
    return p.parse_args()

def get_embedding(base_pair,organism, pdb_id, chain, pdbid_embeddings_dict):
    if pd.isna(base_pair[f"{organism}_nt1_nb"]) or pd.isna(base_pair[f"{organism}_nt2_nb"]):
        return None
    try:
        nt1 = int(base_pair[f"{organism}_nt1_nb"])
    except: # in case the nucleotide id reported in the csv is {number}{letter}
        nt1 = int(base_pair[f"{organism}_nt1_nb"][:-1])
    print(f"{pdb_id}.{chain}")
    try:
        nt2 = int(base_pair[f"{organism}_nt2_nb"])
    except: # in case the nucleotide id reported in the csv is {number}{letter}
        nt2 = int(base_pair[f"{organism}_nt2_nb"][:-1])
        
    base_pair_name = f"{pdb_id}.{chain}.{nt1}_{pdb_id}.{chain}.{nt2}"
    if base_pair_name not in pdbid_embeddings_dict:
        print(f"Missing base pair: {base_pair_name}")
        return None
    return pdbid_embeddings_dict[base_pair_name]

def main():
    args = parse_args()
    embeddings_dict = {pdb_id: torch.load(Path(args.embeddings_dir / pdb_id / "base_pairs.pt")) for pdb_id in ribosome_alignment_pdb_ids}
    
    for ribosome, mapping in PDB_MAPPING.items():
        print(f"ribosome={ribosome}")
        df = pd.read_csv(current_dir / f"alignments/{ribosome}_alignment.csv")
        print(df.IDI)
        df.IDI = df.IDI.apply(lambda name: float(name.replace(",",".")) if isinstance(name, str) else name)
        
        for i in range(len(df)):
            base_pair = df.iloc[i]
            cosine_similarities = []
            tt_basepairs_to_skip = []
            
            for ec_pdb_id, ec_chains in mapping["ec"].items():
                for ec_chain in ec_chains:
                    ec_embedding = get_embedding(base_pair, "ec", ec_pdb_id, ec_chain, embeddings_dict[ec_pdb_id])
                    if ec_embedding is None:
                        continue

                    for tt_pdb_id, tt_chains in mapping["tt"].items():
                        for tt_chain in tt_chains:
                            if (tt_pdb_id, tt_chain) in tt_basepairs_to_skip:
                                continue
                            tt_embedding = get_embedding(base_pair, "tt", tt_pdb_id, tt_chain, embeddings_dict[tt_pdb_id])
                            if tt_embedding is None:
                                tt_basepairs_to_skip.append((tt_pdb_id, tt_chain))
                                continue
                            cosine_similarity = F.cosine_similarity(ec_embedding, tt_embedding, dim=0)
                            cosine_similarities.append(cosine_similarity)
            
            df.at[df.index[i], "cosine_sim"] = np.mean(cosine_similarities)
        
        df.to_csv(current_dir / f"alignments_processed/{ribosome}_alignment_processed.csv")

if __name__ == "__main__":
    main()
# Example usage
# python latent_space_analysis/isostericity/isostericity_evolution_experiment.py --embeddings_dir embeddings/ribosome_rnacoder_basepair_5A_dim64