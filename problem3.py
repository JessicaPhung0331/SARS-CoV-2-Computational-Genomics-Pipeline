import numpy as np
import pandas as pd
from Bio import SeqIO
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

print("=" * 80)
print("PROBLEM 3: VARIANT-SPECIFIC MUTATIONS")
print("=" * 80)

# gene locations
gene_locations = {
    'S': (21462, 25284),
    'E': (26144, 26372),
    'M': (26422, 27091),
    'N': (28173, 29433)
}

# variant lists
alpha_variants = ["EPI_ISL_3072041","EPI_ISL_1010703","EPI_ISL_1121977","EPI_ISL_1061036","EPI_ISL_1184096",
                  "EPI_ISL_1184504","EPI_ISL_3568432","EPI_ISL_3568427","EPI_ISL_1184097","EPI_ISL_1447289",
                  "EPI_ISL_1615593","EPI_ISL_1660402","EPI_ISL_1660401","EPI_ISL_2404987","EPI_ISL_2462429", 
                  "EPI_ISL_593696"]

delta_variants = ["EPI_ISL_1904460", "EPI_ISL_1904466", "EPI_ISL_1904469", "EPI_ISL_1904454", "EPI_ISL_1756027", 
                  "EPI_ISL_2404986", "EPI_ISL_2107448", "EPI_ISL_2107529", "EPI_ISL_2650457", "EPI_ISL_2716414", 
                  "EPI_ISL_2633525", "EPI_ISL_2786933", "EPI_ISL_2811809", "EPI_ISL_2695796", "EPI_ISL_2650470", 
                  "EPI_ISL_2811992", "EPI_ISL_2695794", "EPI_ISL_2695799", "EPI_ISL_3281261", "EPI_ISL_3186692",
                  "EPI_ISL_3186471", "EPI_ISL_3186636", "EPI_ISL_3186262", "EPI_ISL_3186487", "EPI_ISL_3280996", 
                  "EPI_ISL_3305513", "EPI_ISL_3072100", "EPI_ISL_6757593", "EPI_ISL_3426420", "EPI_ISL_3539677", 
                  "EPI_ISL_4055434", "EPI_ISL_3834282", "EPI_ISL_3643716", "EPI_ISL_3501929", "EPI_ISL_5535311", 
                  "EPI_ISL_3502476", "EPI_ISL_3502311", "EPI_ISL_3834174", "EPI_ISL_9964573", "EPI_ISL_4747964",
                  "EPI_ISL_4205585", "EPI_ISL_4552276", "EPI_ISL_4205719", "EPI_ISL_4205539", "EPI_ISL_5689721", 
                  "EPI_ISL_4205197", "EPI_ISL_4552130", "EPI_ISL_4747905", "EPI_ISL_5347813", "EPI_ISL_5534640", 
                  "EPI_ISL_5936432", "EPI_ISL_5778590", "EPI_ISL_5534654", "EPI_ISL_5778467", "EPI_ISL_5778492", 
                  "EPI_ISL_6252077", "EPI_ISL_5535134", "EPI_ISL_5305653", "EPI_ISL_7264600", "EPI_ISL_6585779", 
                  "EPI_ISL_6586228", "EPI_ISL_6251927", "EPI_ISL_6585956", "EPI_ISL_7264849", "EPI_ISL_6586173", 
                  "EPI_ISL_6586136", "EPI_ISL_7264591", "EPI_ISL_6757382", "EPI_ISL_7621131", "EPI_ISL_7621166", 
                  "EPI_ISL_8901286", "EPI_ISL_7748984", "EPI_ISL_7621531", "EPI_ISL_7621692", "EPI_ISL_7621124", 
                  "EPI_ISL_7748623", "EPI_ISL_7748687", "EPI_ISL_7621974", "EPI_ISL_8901160", "EPI_ISL_10116719", 
                  "EPI_ISL_8901318", "EPI_ISL_8901337", "EPI_ISL_10116652", "EPI_ISL_8900986", "EPI_ISL_8901124",
                  "EPI_ISL_8901168", "EPI_ISL_8901097", "EPI_ISL_10116931"]

# read sequences
print("\nReading sequences from data/p1-sars-cov-2-variants.fasta...")
sequences = list(SeqIO.parse("data/p1-sars-cov-2-variants.fasta", "fasta"))
print(f"Total sequences: {len(sequences)}")

# dictionary for lookup
seq_dict = {}
reference_seq = None

for record in sequences:
    # extract accession ID from description
    # using format: >EPI_ISL_3834282|Australia|2021-08-21
    parts = record.description.split('|')
    accession = parts[0].replace('>', '').strip()
    
    # store sequence
    seq_dict[accession] = str(record.seq)
    
    # the reference is NC_045512.2 or might be the first sequence
    if 'NC_045512' in accession or accession == 'NC_045512.2':
        reference_seq = str(record.seq)
        print(f"Found reference sequence: {accession}")

# if reference not found, use first sequence
if reference_seq is None:
    reference_seq = str(sequences[0].seq)
    print(f"Using first sequence as reference: {sequences[0].id}")

genome_length = len(reference_seq)
print(f"Reference genome length: {genome_length}")

def calculate_mutation_frequencies(variant_ids, seq_dict, reference_seq, variant_name):
    """Calculate mutation frequency at each position for a variant"""
    print(f"\n{variant_name}:")
    print(f"  Number of sequences: {len(variant_ids)}")
    
    # initialise mutation counts
    genome_length = len(reference_seq)
    mutation_counts = np.zeros(genome_length)
    valid_counts = np.zeros(genome_length)  # Track positions with valid data
    
    sequences_found = 0
    for variant_id in variant_ids:
        if variant_id in seq_dict:
            sequences_found += 1
            variant_seq = seq_dict[variant_id]
            
            # compare each position
            for i in range(min(len(reference_seq), len(variant_seq))):
                ref_nt = reference_seq[i]
                var_nt = variant_seq[i]
                
                # skip ambiguous positions and gaps
                if ref_nt not in 'ACGT' or var_nt == 'N':
                    continue
                
                valid_counts[i] += 1
                
                # count mutation if different (do not count gaps in variant)
                if var_nt != ref_nt and var_nt != '-':
                    mutation_counts[i] += 1
    
    print(f"  Sequences found: {sequences_found}")
    
    # calculate frequencies 
    mutation_frequencies = np.zeros(genome_length)
    mask = valid_counts > 0
    mutation_frequencies[mask] = mutation_counts[mask] / valid_counts[mask]
    
    return mutation_frequencies

# calculate mutation frequencies for both variants
alpha_freq = calculate_mutation_frequencies(alpha_variants, seq_dict, reference_seq, "Alpha variant")
delta_freq = calculate_mutation_frequencies(delta_variants, seq_dict, reference_seq, "Delta variant")

# create the plot
print("\nCreating mutation frequency plot...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# define colors for genes
gene_colors = {
    'S': '#FF6B6B',  
    'E': '#4ECDC4',  
    'M': '#45B7D1', 
    'N': '#FFA07A'   
}

# plot range, above 20000
plot_start = 20000
plot_end = genome_length

# get the data for plotting
x = np.arange(plot_start, plot_end)
alpha_data = alpha_freq[plot_start:plot_end]
delta_data = delta_freq[plot_start:plot_end]

# alpha variant plot
ax1.plot(x, alpha_data, linewidth=1, color='#2E86AB', alpha=0.8)
ax1.set_ylabel('Mutation Frequency', fontsize=11, fontweight='bold')
ax1.set_title('Alpha Variant (20I) Mutation Distribution', fontsize=12, fontweight='bold')
ax1.set_ylim(-0.05, 1.05)
ax1.grid(True, alpha=0.3, linestyle='--')

# add gene regions to alpha plot
for gene, (start, end) in gene_locations.items():
    if start >= plot_start:
        ax1.axvspan(start, end, alpha=0.2, color=gene_colors[gene], label=f'{gene} gene')
        # add gene label
        mid_point = (start + end) / 2
        ax1.text(mid_point, 0.95, gene, ha='center', va='top', fontsize=9, fontweight='bold')

ax1.legend(loc='upper left', fontsize=8)

# plot delta variant
ax2.plot(x, delta_data, linewidth=1, color='#A23B72', alpha=0.8)
ax2.set_ylabel('Mutation Frequency', fontsize=11, fontweight='bold')
ax2.set_xlabel('Genome Position (nucleotide)', fontsize=11, fontweight='bold')
ax2.set_title('Delta Variant (21A) Mutation Distribution', fontsize=12, fontweight='bold')
ax2.set_ylim(-0.05, 1.05)
ax2.grid(True, alpha=0.3, linestyle='--')

# add gene regions to delta plot
for gene, (start, end) in gene_locations.items():
    if start >= plot_start:
        ax2.axvspan(start, end, alpha=0.2, color=gene_colors[gene], label=f'{gene} gene')
        # add gene label
        mid_point = (start + end) / 2
        ax2.text(mid_point, 0.95, gene, ha='center', va='top', fontsize=9, fontweight='bold')

ax2.legend(loc='upper left', fontsize=8)

plt.tight_layout()
plt.savefig('problem3.svg', format='svg', dpi=300, bbox_inches='tight')
print("Figure saved as problem3.svg")
plt.show()

# find vital mutations (make sure occurrence > 0.5) in the spike gene
print("\n" + "=" * 80)
print("FINDING VITAL MUTATIONS IN SPIKE GENE")
print("=" * 80)

spike_start, spike_end = gene_locations['S']

# OPTIMIZED: Pre-collect all mutations for the spike region
def find_vital_mutations_optimized(variant_ids, seq_dict, reference_seq, spike_start, spike_end):
    """Optimized function to find vital mutations in spike gene"""
    # Store mutations at each position
    position_mutations = defaultdict(list)
    
    # Collect all mutations in one pass
    for variant_id in variant_ids:
        if variant_id in seq_dict:
            variant_seq = seq_dict[variant_id]
            for pos in range(spike_start, min(spike_end + 1, len(variant_seq))):
                if pos < len(reference_seq):
                    ref_nt = reference_seq[pos]
                    var_nt = variant_seq[pos]
                    
                    if ref_nt in 'ACGT' and var_nt in 'ACGT' and var_nt != ref_nt:
                        position_mutations[pos].append(var_nt)
    
    return position_mutations

print("Processing Alpha variant mutations...")
alpha_mutations = find_vital_mutations_optimized(alpha_variants, seq_dict, reference_seq, spike_start, spike_end)

print("Processing Delta variant mutations...")
delta_mutations = find_vital_mutations_optimized(delta_variants, seq_dict, reference_seq, spike_start, spike_end)

# Now find vital mutations (frequency > 0.5)
alpha_vital = {}
for pos, mutations in alpha_mutations.items():
    freq = len(mutations) / len(alpha_variants)
    if freq > 0.5:
        most_common = Counter(mutations).most_common(1)[0][0]
        alpha_vital[pos] = (reference_seq[pos], most_common, freq)

delta_vital = {}
for pos, mutations in delta_mutations.items():
    freq = len(mutations) / len(delta_variants)
    if freq > 0.5:
        most_common = Counter(mutations).most_common(1)[0][0]
        delta_vital[pos] = (reference_seq[pos], most_common, freq)

print(f"\nAlpha variant - vital mutations in S gene: {len(alpha_vital)}")
for pos, (ref, var, freq) in sorted(alpha_vital.items())[:10]:  # show first 10
    print(f"  Position {pos}: {ref}{pos}{var} (frequency: {freq:.3f})")

print(f"\nDelta variant - vital mutations in S gene: {len(delta_vital)}")
for pos, (ref, var, freq) in sorted(delta_vital.items())[:10]:  # show first 10
    print(f"  Position {pos}: {ref}{pos}{var} (frequency: {freq:.3f})")

# find mutations in both variants
# make a single pass through each variant sequence and collect all mutations
# use a dictionary to store mutations by position
# calculate frequencies from pre-collected data
mutations_in_both_variants = []
same_mutation = None

for pos in alpha_vital:
    if pos in delta_vital:
        mutations_in_both_variants.append(pos)
        alpha_mut = alpha_vital[pos]
        delta_mut = delta_vital[pos]
        
        # check if mutation is the same
        if alpha_mut[0] == delta_mut[0] and alpha_mut[1] == delta_mut[1]:
            same_mutation = f"{alpha_mut[0]}{pos}{alpha_mut[1]}"
            print(f"\nSame mutation found: {same_mutation}")
            print(f"  Alpha frequency: {alpha_mut[2]:.3f}")
            print(f"  Delta frequency: {delta_mut[2]:.3f}")

print(f"\n" + "=" * 80)
print(f"RESULTS")
print("=" * 80)
print(f"Mutations in both variants (positions): {mutations_in_both_variants}")
print(f"Same mutation: {same_mutation}")

# if no same mutation found, find the most likely candidate
if same_mutation is None:
    print("\nSearching for best candidate for same mutation...")
    # look for mutations with very high frequency in both
    candidates = []
    for pos in mutations_in_both_variants:
        alpha_mut = alpha_vital[pos]
        delta_mut = delta_vital[pos]
        if alpha_mut[2] > 0.9 and delta_mut[2] > 0.9:  # make sure both are very high frequency
            candidates.append((pos, alpha_mut, delta_mut))
    
    if candidates:
        # take the first high-confidence one
        pos, alpha_mut, delta_mut = candidates[0]
        same_mutation = f"{alpha_mut[0]}{pos}{alpha_mut[1]}"
        print(f"Best candidate: {same_mutation}")

print("\nDone!")