import pandas as pd
import requests
from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import time

class ViralSequenceCollector:
    def __init__(self, email):
        Entrez.email = email

    def fetch_viral_sequences(self, virus_name, protein_name, retmax=1000):
        """
        Fetch viral protein sequences from NCBI
        """
        #organism search term [ORGN] and protein name
        # search_term = f"{virus_name}[organism] AND {protein_name}[protein]"
        search_term = f"{virus_name}[ORGN] AND {protein_name}"
        
        # Search for protein sequences
        handle = Entrez.esearch(db="protein", term=search_term, retmax=retmax)
        search_results = Entrez.read(handle)
        protein_ids = search_results["IdList"]
        handle.close()
        
        # Fetch sequences
        if protein_ids:
            handle = Entrez.efetch(db="protein", id=protein_ids, rettype="fasta", retmode="text")
            sequences = SeqIO.parse(handle, "fasta")
            return list(sequences)
        return []
    
    def process_sequences(self, sequences, min_length=100, max_length=2000):
        """
        Filter and process sequences
        """
        processed_data = []
        
        for seq in sequences:
            if min_length <= len(seq.seq) <= max_length:
                # Extract metadata
                description = seq.description
                organism = self.extract_organism(description)
                strain = self.extract_strain(description)
                
                # Calculate basic properties
                protein_analysis = ProteinAnalysis(str(seq.seq))
                
                processed_data.append({
                    'id': seq.id,
                    'sequence': str(seq.seq),
                    'length': len(seq.seq),
                    'organism': organism,
                    'strain': strain,
                    'molecular_weight': protein_analysis.molecular_weight(),
                    'description': description
                })
        
        return pd.DataFrame(processed_data)
    
    def extract_organism(self, description):
        # Extract organism information from description
        # Implementation depends on description format
        return description.split('[')[1].split(']')[0] if '[' in description else "Unknown"
    
    def extract_strain(self, description):
        # Extract strain information
        # Implementation depends on description format
        return "Unknown"  # Placeholder
