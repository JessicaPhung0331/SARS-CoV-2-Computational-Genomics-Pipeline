import numpy as np
import pandas as pd
from Bio import SeqIO
import json
import matplotlib.pyplot as plt

print("=" * 80)
print("PROBLEM 4: IDENTIFYING VARIANTS (FIXED)")
print("=" * 80)

# load variants
print("\nLoading data/variants.json...")
with open('data/variants.json', 'r') as f:
    variants_data = json.load(f)
print(f"Loaded {len(variants_data)} variants")

# load sequences
print("\nLoading data/p4-aus-spike-proteins.fasta...")
sequences = list(SeqIO.parse("data/p4-aus-spike-proteins.fasta", "fasta"))
print(f"Loaded {len(sequences)} sequences")

# get reference, use first sequence
reference_spike = str(sequences[0].seq)
print(f"Reference length: {len(reference_spike)} amino acids")

def extract_info(description):
    """Extract accession and date"""
    parts = description.split('|')
    accession = parts[-1].strip()
    date_str = parts[1].strip() if len(parts) > 1 else None
    date = None
    if date_str:
        try:
            date = pd.to_datetime(date_str)
        except:
            pass
    return accession, date

def get_sequence_mutations(sequence, reference):
    """Get all mutations present in the sequence compared to reference"""
    mutations = set()
    for i in range(min(len(sequence), len(reference))):
        if sequence[i] != reference[i] and sequence[i] != 'X' and reference[i] != 'X':
            # Store as (position, original, new) - position is 1-indexed
            mutations.add((i + 1, reference[i], sequence[i]))
    return mutations

def get_variant_spike_mutations(variant_mutations):
    """Extract spike protein mutations from variant definition"""
    spike_muts = set()
    for mut_obj in variant_mutations:
        gene = mut_obj.get('gene', '')
        
        # Only count spike protein mutations
        if gene != 'S':
            continue
        
        orig = mut_obj.get('left', '')
        pos = mut_obj.get('pos', 0)
        new = mut_obj.get('right', '')
        
        if orig and pos:
            spike_muts.add((pos, orig, new))
    
    return spike_muts

def classify_sequence(seq, ref, variants):
    """Classify sequence to variant based on mutation matching"""
    
    # Get all mutations in this sequence
    seq_mutations = get_sequence_mutations(seq, ref)
    
    # Check for no mutations
    if len(seq_mutations) == 0:
        return "NO_MUTATIONS"
    
    # Find best matching variant
    best_var = None
    best_match_count = 0
    best_pct = 0.0
    
    for var_name, var_info in variants.items():
        # Get spike protein mutations for this variant
        muts = var_info.get('nonsynonymous', [])
        if not muts:
            continue
        
        variant_spike_muts = get_variant_spike_mutations(muts)
        
        if len(variant_spike_muts) == 0:
            continue
        
        # Count how many variant mutations are present in the sequence
        matches = len(seq_mutations.intersection(variant_spike_muts))
        
        # Calculate percentage based on variant's defining mutations
        pct = matches / len(variant_spike_muts)
        
        # Update best match if this is better
        if matches > best_match_count or (matches == best_match_count and pct > best_pct):
            best_match_count = matches
            best_pct = pct
            best_var = var_name
    
    # Return best if >=51% of variant's mutations are present, else UNKNOWN
    if best_pct >= 0.51:
        return best_var
    else:
        return "UNKNOWN"

# classify all sequences
print("\n" + "=" * 80)
print("CLASSIFYING SEQUENCES")
print("=" * 80)

results = []
for i, record in enumerate(sequences):
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(sequences)}...")
    
    acc, date = extract_info(record.description)
    seq = str(record.seq)
    variant = classify_sequence(seq, reference_spike, variants_data)
    
    results.append({
        'accession': acc,
        'variant': variant,
        'date': date
    })

print(f"Classified {len(results)} sequences")

# create DataFrame
df = pd.DataFrame(results)

# show distribution
print("\nVariant counts:")
for var, count in df['variant'].value_counts().items():
    print(f"  {var}: {count} ({100*count/len(df):.1f}%)")

# save CSV with proper quoting to handle commas in variant names
print("\nSaving problem4-classification.csv...")
df[['accession', 'variant']].to_csv('problem4-classification.csv', 
                                     index=False, 
                                     header=False,
                                     quoting=1)  # QUOTE_ALL
print("Saved (no header, comma-separated, quoted)")

# verify
test = pd.read_csv('problem4-classification.csv', header=None)
print(f"Verified: {len(test)} rows")

# create temporal plot
print("\n" + "=" * 80)
print("CREATING TEMPORAL PLOT")
print("=" * 80)

df_dates = df[df['date'].notna()].copy()
print(f"Sequences with dates: {len(df_dates)}")

if len(df_dates) >= 2:
    df_dates['month'] = df_dates['date'].dt.to_period('M')
    monthly = df_dates.groupby(['month', 'variant']).size().unstack(fill_value=0)
    monthly_pct = monthly.div(monthly.sum(axis=1), axis=0) * 100
    
    print(f"Date range: {df_dates['date'].min()} to {df_dates['date'].max()}")
    print(f"Months: {len(monthly_pct)}")
    
    # plot
    fig, ax = plt.subplots(figsize=(14, 8))
    x = [m.to_timestamp() for m in monthly_pct.index]
    variants = monthly_pct.columns
    data = [monthly_pct[v].values for v in variants]
    colors = plt.cm.tab20(np.linspace(0, 1, len(variants)))
    
    ax.stackplot(x, *data, labels=variants, colors=colors, alpha=0.8)
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_title('SARS-CoV-2 Variants in Australia Over Time', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')
    
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    plt.savefig('problem4.svg', dpi=300, bbox_inches='tight')
    plt.savefig('problem4.png', dpi=300, bbox_inches='tight')
    print("Saved problem4.svg and problem4.png")
    plt.show()
else:
    print("Not enough dates for plot")
