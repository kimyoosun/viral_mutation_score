# make_dummy_data.py
import pandas as pd
import numpy as np
import os

base_dir = "/mnt/mooo/yoosun/army/MSA_Pairformer/frontend/result"
os.makedirs(base_dir, exist_ok=True)

# 1. Dummy MSA File
with open(os.path.join(base_dir, "example.a3m"), "w") as f:
    f.write(">101\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHF\n")
    f.write(">102\nMVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHF\n")

# 2. Dummy Score CSV
df = pd.DataFrame({
    'Mutation': [f'M{i}A' for i in range(1, 21)],
    'Position': range(1, 21),
    'Risk_Score': np.random.rand(20)  # 0~1 사이 랜덤 점수
})
df.to_csv(os.path.join(base_dir, "scores.csv"), index=False)

# 3. Dummy Contact Map (NPY)
contact_map = np.random.rand(50, 50) # 50x50 matrix
np.save(os.path.join(base_dir, "contact_map.npy"), contact_map)

print("Dummy data created in result/ folder.")