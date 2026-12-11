import pandas as pd
df = pd.read_csv("8G3_mut_effect.csv")
# site 순서대로 정렬한 뒤 wildtype을 합쳐서 출력
sequence = "".join(df.drop_duplicates('site').sort_values('site')['wildtype'])
print(f"Sequence (length {len(sequence)}): {sequence}")
