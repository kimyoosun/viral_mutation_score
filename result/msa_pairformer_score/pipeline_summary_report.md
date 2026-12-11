# Pipeline Evaluation Summary

| Virus Description | DMS Dataset | Offset | Vanilla Spearman $\rho$ | Optimized LoRA Spearman $\rho$ | Delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Lassa GPC | `LASSA_GP_Carr_dms.csv` | -1 | 0.4215 | 0.4096 | **-0.0119** |
| Influenza H5 HA | `IAV_H5_HA_Dadonaite_dms.csv` | 0 | 0.3976 | 0.4881 | **+0.0905** |
| Influenza H3 HA | `IAV_H3_HA_Lee_dms.csv` | 0 | 0.3711 | 0.4174 | **+0.0463** |
| Influenza H1 HA (Wu) | `IAV_H1_HA_Wu_dms.csv` | 1 | 0.5223 | 0.5434 | **+0.0211** |
| SARS2 Spike RBD | `SARS2_RBD_Starr_binding_dms.csv` | -318 | 0.3666 | 0.3567 | **-0.0099** |