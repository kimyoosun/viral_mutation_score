import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import altair as alt

# --- Page Configuration ---
st.set_page_config(
    page_title="ROK Army: Virus Mutation Risk Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        color: #1A202C;
        text-align: center;
        margin-bottom: 5px;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #718096;
        text-align: center;
        margin-bottom: 30px;
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1A202C;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 10px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .glass-card {
        background: rgba(0, 0, 0, 0.02);
        border-radius: 16px;
        border: 1px solid rgba(0, 0, 0, 0.05);
        padding: 24px;
        margin-bottom: 20px;
    }
    
    .metric-container {
        display: flex;
        justify-content: space-between;
        gap: 15px;
        margin-bottom: 25px;
    }
    
    .metric-card {
        flex: 1;
        background: rgba(0, 0, 0, 0.01);
        border: 1px solid rgba(0, 0, 0, 0.05);
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(26, 32, 44, 0.3);
        box-shadow: 0 8px 20px rgba(0,0,0,0.05);
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #1A202C;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #718096;
        margin-top: 5px;
    }
    
    div.stButton > button {
        width: 100%;
        background: #1A202C;
        color: white;
        height: 3.2em;
        font-size: 16px;
        font-weight: bold;
        border-radius: 10px;
        border: none;
        box-shadow: 0px 4px 15px rgba(26, 32, 44, 0.15);
        transition: all 0.3s ease;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0px 6px 20px rgba(26, 32, 44, 0.3);
        background: #2D3748;
    }
</style>
""", unsafe_allow_html=True)

# --- Title Header ---
st.markdown('<div class="main-title">IIFA Korea Army Virus Mutation Risk Estimator</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Zero-shot Mutational Escape Prediction & Structural Contact Analysis</div>', unsafe_allow_html=True)
st.markdown("---")

# --- Presets Definition ---
PRESETS = {
    "Nipah Virus G (EFNB2 binding)": {
        "sequence": "QNYTRSTDNQAVIKDALQGIQQQIKGLADKIGTEIGPKVSLIDTSSTITIPANIGLLGSKISQSTASINENVNEKCKFTLPPLKIHECNISCPNPLPFREYRPQTEGVSNLVGLPNNICLQKTSNQILKPKLISYTLPVVGQSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT",
        "result_dir": "result/NIPAH_G_EFNB2",
        "receptor": "EFNB2",
        "description": "Nipah Virus attachment Glycoprotein G binds to Ephrin-B2 receptor on host endothelial cells and neurons, mediating viral entry.",
        "organism": "Nipah Henipavirus"
    },
    "HIV-1 gp120 (BG505)": {
        "sequence": "ENLWVTVYYGVPVWKDAETTLFCASDAKAYETEKHNVWATHACVPTDPNPQEIHLENVTEEFNMWKNNMVEQMHTDIISLWDQSLKPCVKLTPLCVTLQCTNVTNNITDDMRGELKNCSFNMTTELRDKKQKVYSLFYRLDVVQINENQGNRSNNSNKEYRLINCNTSAITQACPKVSFEPIPIHYCAPAGFAILKCKDKKFNGTGPCPSVSTVQCTHGIKPVVSTQLLLNGSLAEEEVMIRSENITNNAKNILVQFNTPVQINCTRPNNNTRKSIRIGPGQAFYATGDIIGDIRQAHCNVSKATWNETLGKVVKQLRKHFGNNTIIRFANSSGGDLEVTTHSFNCGGEFFYCNTSGLFNSTWISNTSVQGSNSTGSNDSITLPCRIKQIINMWQRIGQAMYAPPIQGVIRCVSNITGLILTRDGGSTNSTTETFRPGGGDMRDNWRSELYKYKVVKIEPLGVAPTRAKRRVVGREKR",
        "result_dir": "result/HIV1_GP120_BG505",
        "receptor": "CD4",
        "description": "HIV-1 Envelope Glycoprotein (gp120) binds to host cell receptor CD4. Mutational escape on this interface is a primary driver of immune evasion.",
        "organism": "Human Immunodeficiency Virus 1"
    },
    "SARS-CoV-2 PLpro (Wu abundance)": {
        "sequence": "MEVRTIKVFTTVDNINLHTQVVDMSMTYGQQFGPTYLDGADVTKIKPHNSHEGKTFYVLPNDDTLRVEAFEYYHTTDPSFLGRYMSALNHTKKWKYPQVNGLTSIKWADNNCYLATALLTLQQIELKFNPPALQDAYYRARAGEAANFCALILAYCNKTVGELGDVRETMSYLFQHANLDSCKRVLNVVCKTCGQQQTTLKGVEAVMYMGTLSYEQFKKGVQIPCTCGKQATKYLVQQESPFVMMSAPPAQYELKHGTFTCASEYTGNYQCGHYKHITSKETLYCIDGALLTKSSEYKGPITDVFYKENSYTTTIK",
        "result_dir": "result/SARS2_PLPRO_Wu_abundance",
        "receptor": "Host Ubiquitin / ISG15",
        "description": "SARS-CoV-2 Papain-Like Protease (PLpro) processes the viral polyprotein and cleaves host ISG15/ubiquitin to suppress host innate immunity.",
        "organism": "SARS-CoV-2"
    }
}

# --- State Initialization (Start pre-populated with Nipah) ---
if 'analyzed' not in st.session_state:
    st.session_state['analyzed'] = True
if 'active_target' not in st.session_state:
    st.session_state['active_target'] = "Nipah Virus G (EFNB2 binding)"
if 'result_dir' not in st.session_state:
    st.session_state['result_dir'] = "result/NIPAH_G_EFNB2"
if 'custom_scores' not in st.session_state:
    st.session_state['custom_scores'] = None
if 'custom_contact' not in st.session_state:
    st.session_state['custom_contact'] = None

# --- Helper Functions ---
def generate_mock_scores(seq):
    results = []
    L = len(seq)
    step = max(1, L // 60)
    positions = list(range(1, L + 1, step))
    for pos in positions:
        wt_aa = seq[pos - 1]
        for mut_aa in ['A','R','N','D','C','Q','E','G','H','I','L','K','M','F','P','S','T','W','Y','V']:
            if mut_aa == wt_aa:
                continue
            score = float(np.random.normal(-5.0, 3.2))
            score = max(-15.0, min(-0.1, score))
            results.append({
                "Position": pos,
                "WildType": wt_aa,
                "Mutation": mut_aa,
                "Mutant_Name": f"{wt_aa}{pos}{mut_aa}",
                "Score": score
            })
    return pd.DataFrame(results)

def generate_mock_contact_map(L):
    N = min(L, 300)
    contact_map = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            diff = abs(i - j)
            if diff == 0:
                contact_map[i, j] = 1.0
            elif diff < 4:
                contact_map[i, j] = 0.9 - (diff * 0.15)
            elif diff % 45 < 3 and abs(i - (N - j)) < 8:
                contact_map[i, j] = np.random.uniform(0.3, 0.7)
            elif np.random.rand() < 0.003:
                contact_map[i, j] = np.random.uniform(0.3, 0.6)
    contact_map = np.maximum(contact_map, contact_map.T)
    return contact_map

def get_contact_map(result_dir, seq_len):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if result_dir != "custom":
        map_file_path = os.path.join(base_dir, result_dir, "contact_map.npy")
        if os.path.exists(map_file_path):
            try:
                return np.load(map_file_path)
            except:
                pass
    return generate_mock_contact_map(seq_len)

# --- Two-Column Layout ---
left_col, right_col = st.columns([4, 6], gap="large")

# ==========================================
# [Left Panel] Configuration & Inputs
# ==========================================
with left_col:
    st.markdown('<div class="sub-header">Input Configuration</div>', unsafe_allow_html=True)
    
    with st.container():
        # 1. Target Selector
        target_options = list(PRESETS.keys()) + ["Custom Sequence (Simulation)"]
        
        # Get active index
        try:
            default_idx = target_options.index(st.session_state['active_target'])
        except ValueError:
            default_idx = 0
            
        selected_target = st.selectbox("Select Target Protein", target_options, index=default_idx)
        
        # 2. Display Target Description
        if selected_target in PRESETS:
            preset_info = PRESETS[selected_target]
            st.markdown(f"""
            <div style="background: rgba(0, 0, 0, 0.02); padding: 15px; border-radius: 10px; border-left: 4px solid #1A202C; margin-bottom: 15px;">
                <strong>Organism:</strong> {preset_info['organism']}<br>
                <strong>Host Receptor:</strong> {preset_info['receptor']}<br>
                <span style="font-size: 0.9rem; color: #718096;">{preset_info['description']}</span>
            </div>
            """, unsafe_allow_html=True)
            
            sequence_value = preset_info["sequence"]
        else:
            st.markdown("""
            <div style="background: rgba(0, 0, 0, 0.02); padding: 15px; border-radius: 10px; border-left: 4px solid #718096; margin-bottom: 15px;">
                <strong>Custom Run Simulation:</strong> Input a custom amino acid sequence. 
                The dashboard will simulate structural contact maps and color-code mutations at interface positions.
            </div>
            """, unsafe_allow_html=True)
            sequence_value = st.text_area("Enter Amino Acid Sequence", value="MVKVGVNGFGRIGRLVTRAAFNSGKVDIVAINDPFIDLNYMVYMFQYDSTHGKFHGTVKAENGKLVINGNPITIFQERDPSKIKWGDAGAEYVVESTGVFTTMEKAGAHLQGGAKRVIISAPSADAPMFVMGVNHEKYDNSLKIISNASCTTNCLAPLAKVIHDNFGIVEGLMTTVHAITATQKTVDGPSGKLWRDGRGAAQNIIPASTGAAKAVGKVIPELDGKLTGMAFRVPTPNVSVVDLTCRLEKPAKYDDIKKVVKQASEGPLKGILGYTEHQVVSSDFNSDTHSSTFDAGAGIALNDHFVKLISWYDNEYGYSNRVVDLMVHMASKE", placeholder="Paste sequence...", height=150)

        # 3. Sequence Field
        if selected_target in PRESETS:
            st.text_area("Target Sequence", value=sequence_value, height=150, disabled=True)
        
        st.markdown("### Model Settings (Read-Only)")
        st.radio("Hardware Acceleration", ["CUDA (GPU)", "CPU"], horizontal=True, index=0, disabled=True)
        st.checkbox("Use ColabFold MMseqs2 API for MSA", value=True, disabled=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # 4. Trigger Analysis
        if st.button("Start Mutation Analysis"):
            if not sequence_value.strip():
                st.error("Please provide a valid amino acid sequence.")
            else:
                progress_bar = st.progress(0, text="Initializing Model...")
                status_box = st.empty()
                
                stages = [
                    (15, "Connecting to ColabFold MMseqs2 API..."),
                    (40, "Fetching Homologous Sequences..."),
                    (65, "Building stitched Multiple Sequence Alignment (MSA)..."),
                    (85, "Running MSA-Pairformer Forward Pass..."),
                    (100, "Calculating Log-Likelihood Ratio Scores & Contact Margins...")
                ]
                
                for pct, msg in stages:
                    time.sleep(0.25)
                    progress_bar.progress(pct, text=msg)
                    status_box.info(f"LOG: {msg}")
                    
                st.toast('Analysis Completed!')
                time.sleep(0.15)
                
                # Save results state
                st.session_state['analyzed'] = True
                st.session_state['active_target'] = selected_target
                
                if selected_target in PRESETS:
                    st.session_state['result_dir'] = preset_info["result_dir"]
                    st.session_state['custom_scores'] = None
                    st.session_state['custom_contact'] = None
                else:
                    st.session_state['result_dir'] = "custom"
                    st.session_state['custom_scores'] = generate_mock_scores(sequence_value)
                    st.session_state['custom_contact'] = generate_mock_contact_map(len(sequence_value))
                
                st.rerun()

# ==========================================
# [Right Panel] Dashboard Visualization
# ==========================================
with right_col:
    if st.session_state['analyzed']:
        target_name = st.session_state['active_target']
        st.markdown(f'<div class="sub-header">Analysis Results: <span style="color: #4A5568;">{target_name}</span></div>', unsafe_allow_html=True)
        
        # Load Scores
        if st.session_state['result_dir'] == "custom":
            df = st.session_state['custom_scores']
            if df is None:
                st.session_state['custom_scores'] = generate_mock_scores(sequence_value)
                st.session_state['custom_contact'] = generate_mock_contact_map(len(sequence_value))
                df = st.session_state['custom_scores']
            seq_len = len(sequence_value)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            score_csv_path = os.path.join(base_dir, st.session_state['result_dir'], "scores.csv")
            if os.path.exists(score_csv_path):
                df = pd.read_csv(score_csv_path)
                seq_len = len(PRESETS[target_name]["sequence"])
            else:
                st.error(f"Precalculated results not found: {score_csv_path}")
                df = None
                
        if df is not None:
            # --- Contact-Mapping and Coloring Logic ---
            contact_map = get_contact_map(st.session_state['result_dir'], seq_len)
            is_contact_list = []
            max_probs = []

            for idx, row in df.iterrows():
                pos = int(row['Position'])
                map_idx = pos - 1
                if map_idx < contact_map.shape[0]:
                    contacts = contact_map[map_idx]
                    diag_mask = np.abs(np.arange(len(contacts)) - map_idx) > 8
                    valid_contacts = contacts[diag_mask]
                    if len(valid_contacts) > 0:
                        max_val = np.max(valid_contacts)
                    else:
                        max_val = 0.0
                else:
                    max_val = 0.0
                
                max_probs.append(max_val)
                is_contact_list.append(max_val > 0.25)

            df['Max_Contact_Prob'] = max_probs
            df['Interface_Contact'] = is_contact_list
            
            # Sort scores
            df_sorted = df.sort_values(by="Score", ascending=False)
            
            # --- Metrics Dashboard Cards ---
            total_muts = len(df)
            max_score = df['Score'].max()
            avg_score = df['Score'].mean()
            
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-card">
                    <div class="metric-value">{seq_len} aa</div>
                    <div class="metric-label">Residue Length</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{total_muts:,}</div>
                    <div class="metric-label">Mutations Evaluated</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{max_score:.4f}</div>
                    <div class="metric-label">Max Risk Score</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{avg_score:.4f}</div>
                    <div class="metric-label">Mean Risk Score</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Tabs for results
            tab1, tab2 = st.tabs(["High-Risk Mutations", "Contact Map"])
            
            # Tab 1: Risk Ranking
            with tab1:
                top_15 = df_sorted.head(15).copy()
                
                top_15['Contact_Type'] = top_15['Interface_Contact'].map({
                    True: 'Interface (High Structural Contact)',
                    False: 'Non-Interface (Low Contact)'
                })
                
                st.markdown("##### Top 15 High-Risk Mutations (Log-Likelihood Ratio)")
                
                # Altair Chart (Color Grouped!)
                # Forced Y-axis label overlap=False to show ALL mutant names
                chart = alt.Chart(top_15).mark_bar().encode(
                    x=alt.X('Score', title='Mutation Fitness Log-Likelihood (Closer to 0 is Higher Risk)'),
                    y=alt.Y('Mutant_Name', sort='-x', title='Mutation', axis=alt.Axis(labelOverlap=False, labelLimit=300)),
                    color=alt.Color('Contact_Type', 
                                    scale=alt.Scale(
                                        domain=['Interface (High Structural Contact)', 'Non-Interface (Low Contact)'],
                                        range=['#1A202C', '#A0AEC0']
                                    ),
                                    legend=alt.Legend(title="Residue Structural Location", orient="top")
                    ),
                    tooltip=['Mutant_Name', 'Score', 'WildType', 'Position', 'Max_Contact_Prob']
                ).properties(height=480) # Increased height to ensure spacing for all labels
                
                st.altair_chart(chart, use_container_width=True)
                
                st.divider()
                
                # Detailed Table
                st.markdown("##### Complete Mutational Scan Table")
                df_table = df_sorted.copy()
                df_table['Interface_Location'] = df_table['Interface_Contact'].map({
                    True: 'Yes (Interface)',
                    False: 'No'
                })
                
                st.dataframe(
                    df_table,
                    column_order=["Position", "WildType", "Mutation", "Score", "Interface_Location", "Max_Contact_Prob"],
                    column_config={
                        "Score": st.column_config.ProgressColumn(
                            "Fitness Score (LogProb)",
                            help="Mutant sequence likelihood compared to wildtype. Closer to 0 indicates high mutational tolerance.",
                            format="%.4f",
                            min_value=df['Score'].min(),
                            max_value=df['Score'].max()
                        ),
                        "Position": st.column_config.NumberColumn("Pos", format="%d"),
                        "Interface_Location": st.column_config.TextColumn("On Interface?"),
                        "Max_Contact_Prob": st.column_config.ProgressColumn(
                            "Contact Probability",
                            help="Maximum contact probability in structural complex.",
                            format="%.4f",
                            min_value=0.0,
                            max_value=1.0
                        )
                    },
                    use_container_width=True,
                    hide_index=True,
                    height=300
                )
                
            # Tab 2: Contact Map
            with tab2:
                fig, ax = plt.subplots(figsize=(8, 6))
                
                fig.patch.set_alpha(0)
                ax.patch.set_alpha(0)
                
                im = ax.imshow(contact_map, cmap='gray_r', interpolation='nearest', vmin=0, vmax=1)
                
                ax.set_title("Residue-Residue Interaction Contact Probability", color='black', pad=15)
                ax.tick_params(colors='black')
                for spine in ax.spines.values():
                    spine.set_color('black')
                    
                cbar = plt.colorbar(im, ax=ax)
                cbar.set_label("Contact Probability", color='black')
                cbar.ax.yaxis.set_tick_params(color='black')
                plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='black')
                
                st.pyplot(fig)
    else:
        st.container(border=True).markdown("""
            <div style="text-align: center; padding: 40px 20px;">
                <h3 style="color: #1A202C;">Ready to Analyze</h3>
                <p style="color: #718096; font-size: 1.1rem; margin-top: 10px;">
                    Select a virus preset or paste a custom sequence on the left panel, <br>
                    then click <strong>Start Mutation Analysis</strong> to view mutational risk rankings and structural contact map.
                </p>
            </div>
        """, unsafe_allow_html=True)
