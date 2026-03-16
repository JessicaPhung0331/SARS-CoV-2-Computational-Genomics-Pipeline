import numpy as np
import pandas as pd
from helper_functions import kimura_two_parameter, jukes_cantor
from Bio import SeqIO

print("=" * 80)
print("BONUS PROBLEM: K2P VS JC DISTANCE COMPARISON")
print("=" * 80)

# load SARS-CoV-2 sequences 
print("\nReading SARS-CoV-2 sequences...")
sequences = list(SeqIO.parse("data/p1-sars-cov-2-variants.fasta", "fasta"))
print(f"Number of sequences: {len(sequences)}")

# get reference sequence 
reference = str(sequences[0].seq)
genome_length = len(reference.replace('-', ''))
print(f"Reference sequence length: {genome_length} bp")

# parse dates from sequence descriptions
print("\nParsing dates...")

# same as problem 1
def parse_date_custom(date_str):
    """Parse dates in YYYY-MM-DD format"""
    if pd.isna(date_str) or date_str is None or date_str == '':
        return pd.NaT
    
    date_str = str(date_str).strip()
    
    # try different formats
    formats = [
        '%Y-%m-%d',      # 2021-08-21
        '%Y/%m/%d',      # 2021/08/21
        '%d-%m-%Y',      # 21-08-2021
        '%d/%m/%Y',      # 21/08/2021
    ]
    
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except:
            continue
    
    # last resort, pandas auto parser
    try:
        return pd.to_datetime(date_str, errors='coerce')
    except:
        return pd.NaT

# extract dates from sequence descriptions
data = []
for idx, record in enumerate(sequences):
    description = record.description
    
    # using format >EPI_ISL_3834282|Australia|2021-08-21
    # split by pipe
    parts = description.split('|')
    
    if len(parts) >= 3:
        date_str = parts[2].strip()
    elif len(parts) == 2:
        date_str = parts[1].strip()
    else:
        date_str = None
    
    data.append({
        'idx': idx,
        'date_str': date_str
    })

df = pd.DataFrame(data)
df['date'] = df['date_str'].apply(parse_date_custom)

# find the earliest and latest dates
valid_dates = df['date'].dropna()
if len(valid_dates) > 0:
    earliest_date = valid_dates.min()
    latest_date = valid_dates.max()
    days_elapsed = (latest_date - earliest_date).days
    print(f"Date range: {earliest_date} to {latest_date}")
    print(f"Days elapsed: {days_elapsed} days")
else:
    print("WARNING: Could not parse dates, using default")
    days_elapsed = 365  # default fallback

# calculate K2P distances and collect transition and transversion data
print("\nCalculating distances and counting substitutions...")
k2p_distances = []
jc_distances = []
transitions_list = []
transversions_list = []

for seq_record in sequences[1:]:  # skip first (reference itself)
    seq = str(seq_record.seq)
    
    # calculate distances
    k2p_dist = kimura_two_parameter(reference, seq)
    jc_dist = jukes_cantor(reference, seq)
    
    k2p_distances.append(k2p_dist)
    jc_distances.append(jc_dist)
    
    # count transitions and transversions
    transitions = {('A', 'G'), ('G', 'A'), ('C', 'T'), ('T', 'C')}
    ti_count = 0
    tv_count = 0
    
    for ref_base, seq_base in zip(reference, seq):
        if ref_base == '-' or seq_base == '-':
            continue
        if ref_base != seq_base:
            if (ref_base, seq_base) in transitions:
                ti_count += 1
            else:
                tv_count += 1
    
    transitions_list.append(ti_count)
    transversions_list.append(tv_count)

# calculate average distances
avg_k2p_distance = np.mean(k2p_distances)
avg_jc_distance = np.mean(jc_distances)

# calculate mutation rates using K2P
sars_cov_2_per_genome_per_day_k2p = avg_k2p_distance / days_elapsed
sars_cov_2_per_nt_per_day_k2p = sars_cov_2_per_genome_per_day_k2p / genome_length

# calculate averages for analysis
avg_transitions = np.mean(transitions_list)
avg_transversions = np.mean(transversions_list)
ti_tv_ratio = avg_transitions / avg_transversions if avg_transversions > 0 else float('inf')

# calculate difference between JC and K2P
distance_diff = abs(avg_jc_distance - avg_k2p_distance)
percent_diff = (distance_diff / avg_jc_distance) * 100 if avg_jc_distance > 0 else 0

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)
print(f"Average JC distance: {avg_jc_distance:.6f}")
print(f"Average K2P distance: {avg_k2p_distance:.6f}")
print(f"Difference: {distance_diff:.6f} ({percent_diff:.2f}%)")
print(f"\nAverage transitions per sequence: {avg_transitions:.2f}")
print(f"Average transversions per sequence: {avg_transversions:.2f}")
print(f"Ti/Tv ratio: {ti_tv_ratio:.2f}")
print(f"\nK2P mutation rate per genome per day: {sars_cov_2_per_genome_per_day_k2p:.6f}")
print(f"K2P mutation rate per nucleotide per day: {sars_cov_2_per_nt_per_day_k2p:.9f}")

print("\n" + "=" * 80)
print("FINAL ANSWERS:")
print("=" * 80)
print(f"sars_cov_2_per_genome_per_day_k2p = {sars_cov_2_per_genome_per_day_k2p:.6f}")
print(f"sars_cov_2_per_nt_per_day_k2p = {sars_cov_2_per_nt_per_day_k2p:.9f}")