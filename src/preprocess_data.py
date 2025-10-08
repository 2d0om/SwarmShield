import pandas as pd
import glob

# Process CICIDS2017 parquet files
parquet_files = glob.glob("data/raw_*.parquet")
df_parquet_list = []
for file in parquet_files:
    df = pd.read_parquet(file)
    df_parquet_list.append(df)

df_cicids = pd.concat(df_parquet_list, ignore_index=True)
df_cicids.fillna(0, inplace=True)
df_cicids['stage'] = df_cicids['Label'].apply(lambda x: 1 if 'Attack' in str(x) or 'Infiltration' in str(x) else 0)

# Process AWS and Ransomware CSV files
csv_files = glob.glob("data/raw_*.csv")
df_csv_list = []
for file in csv_files:
    df = pd.read_csv(file)
    df_csv_list.append(df)

df_csv = pd.concat(df_csv_list, ignore_index=True)
df_csv.fillna(0, inplace=True)
df_csv['stage'] = df_csv.apply(
    lambda row: 1 if ('PutObject' in str(row.get('eventName', '')) or 'encrypt' in str(row.get('event_type', ''))) else 0,
    axis=1
)

# Combine all data
df_combined = pd.concat([df_cicids, df_csv], ignore_index=True)
df_combined.to_csv("data/processed_all.csv", index=False)
print("All data processed into data/processed_all.csv!")