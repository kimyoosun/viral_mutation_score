import pandas as pd
from pathlib import Path

def main():
    csv_path = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah/8G3_mut_effect.csv")
    
    # Load the DMS dataset
    df = pd.read_csv(csv_path)
    
    # Sort by escape_mean in descending order to find the strongest escape mutations
    # We drop any NaNs in escape_mean to ensure clean sorting
    top_escapes = df.dropna(subset=['escape_mean']).sort_values(by='escape_mean', ascending=False)
    
    print("=== Top 15 Mutations with the Highest Escape Mean (Antibody 8G3) ===")
    print(top_escapes[['site', 'wildtype', 'mutant', 'mutation', 'escape_mean', 'times_seen']].head(15).to_string(index=False))
    
    # Also find which sites (residues) have the highest total/average escape across all their mutations
    site_escapes = top_escapes.groupby('site')['escape_mean'].sum().sort_values(ascending=False).head(10)
    print("\n=== Top 10 Sites (Residues) most critical for 8G3 antibody escape ===")
    for site, total_escape in site_escapes.items():
        print(f"Site {site}: Total Escape = {total_escape:.4f}")

if __name__ == "__main__":
    main()
