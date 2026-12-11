import pandas as pd
from pathlib import Path

def main():
    data_dir = Path("/mnt/mooo/yoosun/army/viral-escape-plm/yoosun_nipah")
    contacts_csv = data_dir / "2VSM_binding_pairs.csv"
    dms_csv = data_dir / "8G3_mut_effect.csv"
    
    # 1. Load Contact Map Residues (Pathogen/NiV-G side only)
    if not contacts_csv.exists():
        print("Error: 2VSM_binding_pairs.csv not found. Please run extract_2vsm_contacts.py first.")
        return
        
    contacts_df = pd.read_csv(contacts_csv)
    # Get unique pathogen residue IDs involved in binding the host receptor (Ephrin-B2)
    binding_residues = set(contacts_df['Pathogen_ResID'].unique())
    print(f"Number of NiV-G residues binding to Host Receptor (Ephrin-B2): {len(binding_residues)}")
    
    # 2. Load DMS Escape Data
    dms_df = pd.read_csv(dms_csv)
    
    # Find sites with significant escape. Let's calculate total escape per site.
    site_escapes = dms_df.dropna(subset=['escape_mean']).groupby('site')['escape_mean'].sum().reset_index()
    
    # Filter for sites that have a strictly positive total escape score (indicating they are escape hotspots)
    escape_hotspots_df = site_escapes[site_escapes['escape_mean'] > 0.1].sort_values(by='escape_mean', ascending=False)
    escape_sites = set(escape_hotspots_df['site'].unique())
    print(f"Number of significant 8G3 Antibody escape sites: {len(escape_sites)}")
    
    # 3. Find the Overlap
    overlap = binding_residues.intersection(escape_sites)
    
    print("\n" + "="*60)
    print("🎯 OVERLAP ANALYSIS: Receptor Binding Sites vs Antibody Escape Sites")
    print("="*60)
    
    if len(overlap) > 0:
        print(f"Found {len(overlap)} overlapping residues!")
        print("These residues are physically involved in attaching to the human cell,")
        print("AND mutating them causes the virus to escape the 8G3 antibody.\n")
        
        # Display the overlapping sites with their escape scores
        overlap_details = escape_hotspots_df[escape_hotspots_df['site'].isin(overlap)]
        print(overlap_details.to_string(index=False))
        
        print("\n[Conclusion]")
        print("Yes! The 8G3 antibody likely neutralizes the virus by directly binding to and blocking")
        print("the exact same 'Receptor Binding Motif' that the virus uses to infect host cells.")
        print("Mutations here are 'dangerous' because they evade the antibody, but the virus must")
        print("be careful: if it mutates these overlapping sites too much, it might lose its ability")
        print("to bind the host receptor (Ephrin-B2) and become non-infectious (fitness cost).")
    else:
        print("No overlap found. The antibody might bind to a completely different epitope away from the receptor binding site.")

if __name__ == "__main__":
    main()
