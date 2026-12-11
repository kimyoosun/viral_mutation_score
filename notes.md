## Python

### Variable keywords

```python
global_var = 10
def outer_function():
    count = 0  # Variable in the enclosing scope

    def inner_function():
        nonlocal count  # Declare 'count' as nonlocal
        global global_var
        count += 1
        global_var += 10
        print(f"Inner function count: {count}")

    inner_function()
    print(f"Outer function count: {count}")
    print(f"Outer function global_var: {global_var}")

outer_function()
```
`nonlocal`: used within nested functions to declare variable being referenced belongs to enclosing scope (`outer_function`)

`global`: used inside function to access variable defined at global scope (module level)

Without keywords, you get an `UnboundLocalError`

### Built-in Python decorators

`@staticmethod`: regular functions that do not interact with class/instance's state, but is simply logically grouped with other class/instance methods
`@classmethod`: 
`@property`: define methods that can be accessed like attributes. Typically used to create "getter," "setter," and "deleter" methods for class attributes, providing controlled access + modification


## Notes for Protein Biology

### PDB Structures

SMCRA Hierarchy
1. **Structure**
2. **Model**: specific *conformation* (3D structure) representing complete set of atomic coordinates for biological macromolecule. There can be multiple models, common in structures determined by Nuclear Magnetic Resonance (NMR) spectroscopy which yields an ensemble of possible structures. X-ray crystallography typically yields just one model.
3. **Chain**: Each model is composed of one or more polypeptide chains (or other molecules like DNA/RNA).
4. **Residue**: Within each chain are individual residues, which are the amino acids (or nucleotides) that make up the polymer.
5. **Atom**: Each residue is composed of individual atoms, which are the most granular level.

### Contacts

#### Residue Atomic Structure

Terminologies
- **Backbone**: long, invariant chain of repeating atoms that forms the structural core of the molecule. Includes the N = amino group (NH2), C = carboxyl (COOH), H = hydrogen atom, and Cα = carbon alpha. When AAs join through peptide bonds, the groups form a repetitive sequence that runs the entire length of the protein.
- **Side Chain** (R group): only variable component, R groups stick out from the main structure. Side chains project out to the sides, form unique interactions that allow proteins to fold into specific 3D shapes and perform biological function.

Using Cα-Cα distance for inferring contact
- Alpha carbon (Cα) is directly attached to functional group (carboxyl), and connects the carboxyl to amino group. Cβ is the next carbon along the chain, attached to Cα.
- Cα-Cα distances define contact maps and coarse-grained models, measuring proximity of backbone elements. Cα = simple spatial marker
- the distance between the Cα atoms of two different AA residues in a protein chain
- typically adjacent Cα atoms in protein backbone is 3.8 angstroms (Å = 0.1 nm)
- Cα atom is the central point within the residue, linking the backbone (N-Cα-C) and the variable side chain (R), making it a convenient 'virtual atom' for structural analysis

Why the Cβ is preferred for distance in ESM
- Cβ is the first side-chain atom (except for glycine, which has no R group), making it a better proxy for where the residue is located in 3D space. Cα lies on the backbone and is less sensitive to side-chain orientation
- CASP defines residue-residue contact as distance between their Cβ atoms is below a threshold (often 8 Å). Convention is widely used in many benchmarks.
- Two residues can have Cα atoms close in space just because the backbone curves, while their side chains point away and do not interact. Hence, Cβ distances are more selective for true packing contacts
- Using backbone atoms (N, Cα, C) for retrieving Cβ coordinates deterministically is much better rather than raw measurement. Measurements of side chain atom coordinates such as Cβ can be messy since side chains are flexible. Hence, the definition makes it "residue-independent" and produces an idealized but robust proxy.

Side Chain Heavy Atoms instead?


## Project Outline

### Part 1: Methodology for Viral Forecasting

To forecast future variants, you need to combine viability (fitness), binding affinity (interface changes), and the evolutionary trajectory.

#### Step 1: Data Preparation and Model Input
- Generate Comprehensive MSAs: Create high-quality MSAs for both the viral protein (Spike RBD) and the host receptor (ACE2). For the host, you can use conservation data across mammals to understand constraints.
- Joint Input Formatting: Input the concatenated sequences into the MSA Pairformer model (`[ACE2_SEQ] [SEP] [SPIKE_SEQ]`).

#### Step 2: Prediction of Variant Effects (DMS-Scale)
For every possible single point mutation (SPM) in the Spike protein's RBD:
- Predict Inferred Fitness (Viability):
Use the MSA Pairformer in a zero-shot variant effect prediction mode. Models like the original ESM or MSA Transformer can often predict an "evolutionary index" or log-likelihood score for a sequence variant. This score is a proxy for how "natural" or "viable" that sequence is within the evolutionary landscape (i.e., whether the protein folds correctly and maintains basic function).
- Predict Interface Alterations (Binding Changes):
Generate two inter-protein contact maps: one for the wild-type (WT) complex and one for the mutant (MT) complex.
Calculate the change in the contact map ($\Delta$ Contact Map) between WT and MT. Focus specifically on the probability changes at known interface residues. This identifies if a mutation creates a beneficial new contact or breaks an essential old one.

#### Step 3: Integrating Predictions for Forecasting
Combine the fitness score (Step 2A) and the binding change score (Step 2B) to identify a shortlist of high-risk mutations:
- Filter 1: Viable Mutations. Discard mutations with very low fitness scores. The virus must function to spread.
- Filter 2: Enhanced Binding/Escape: Prioritize mutations that show an increase in beneficial contact probabilities (e.g., increased affinity) or mutations known to evade antibody binding (immune escape).

Forecasting: The mutations that score highest in both viability and enhanced binding/immune escape are the most likely candidates to appear in future circulating variants.


### Part 2: Best Benchmarking Practices

 To ensure your methodology is robust, you must benchmark your predictions against available experimental ground truth data (Deep Mutational Scanning, DMS). 1. Benchmark against Experimental Binding Affinity ($\Delta \Delta G$) Ground Truth Datasets: Use publicly available DMS datasets for the SARS-CoV-2 Spike RBD and human ACE2 binding (e.g., from the Bloom lab or other relevant research groups). These studies experimentally measure the effect of thousands of mutations on binding affinity.Metrics: Benchmark your contact map changes against the experimental ($\Delta \Delta G$) values using metrics like Spearman or Pearson correlation coefficients to show that changes in your inferred contact map correlate with actual binding changes.

2. Benchmark against Functional "Escape Maps"
- Ground Truth Datasets: Use data from experimental immune escape mapping studies, which identify which mutations allow the virus to escape neutralization by specific antibodies or convalescent plasma.
- Metrics: Validate whether your model's predicted viable mutations overlap significantly with experimentally verified escape mutations.


3. Benchmark against Real-World Variant Prevalence
- Ground Truth Data: Use global genomic surveillance data from databases like GISAID or outbreak.info.
- Metrics: Compare your list of forecasted mutations with those that actually appeared in successful variants of concern (Alpha, Delta, Omicron, etc.). A good forecasting method should rank N501Y, K417N, E484K, etc., highly on its prediction list before they became globally dominant.

By following this benchmarking process, you can validate the predictive power of your MSA Pairformer-based framework before using it to forecast novel, emergent mutations.


### Biotite package notes

`.pdbx` file structure
- `.cif/.pdbx` format replaces the deprecated `.pdb` to support larger structures and annotations
- 5 levels of data hierarchy
    - File: entirety of PDBx File
    - Block: data of single structure (e.g. 1AK4)
    - Category: coherent group of data (e.g. `atom_site` for describing atoms)
    - Column: contains values of specific type (ex. `atom_site.Cartn_x` contains x coordinates for each atom). Contains two data instances: `data`, `mask`.

`biotite.structure`
- three data types: `Atom` (single atom) `AtomArray` (single model), `AtomArrayStack` (multiple models)
- For `AtomArrayStack`, same atoms but different coordinates

### MSA Pairformer

Getting paired MSAs from ColabFold: `get_paired_msa`

Creating cache key that is unique to job
```python
# Store cache key for later use - always use distance=20 for caching
cache_key = msa._get_cache_key(sequences, fetch_genomic_distance, prefix)
```

Submit job or load MSA from cache
```python
job_id, from_cache = msa.submit_or_load_from_cache(sequences, fetch_genomic_distance, prefix, use_cache)
```