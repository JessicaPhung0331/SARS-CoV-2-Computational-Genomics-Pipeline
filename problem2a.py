import numpy as np
import pandas as pd
from Bio import SeqIO
import matplotlib.pyplot as plt
from helper_functions import jukes_cantor

print("=" * 80)
print("PROBLEM 2: EBOLA AND ZIKA VIRUS MUTATION RATES")
print("=" * 80)

def analyse_virus_mutation_rate(fasta_file, virus_name, include_reference=False):
    """Analyse mutation rate for a given virus dataset"""
    print(f"\n{'=' * 80}")
    print(f"Analyzing {virus_name}")
    print(f"{'=' * 80}")
    
    # read sequences
    sequences = list(SeqIO.parse(fasta_file, "fasta"))
    print(f"Total sequences: {len(sequences)}")
    
    # use first sequence as reference
    reference = sequences[0]
    reference_seq = str(reference.seq)
    print(f"Reference: {reference.id}")
    print(f"Reference sequence length: {len(reference_seq)} bp")
    
    # show first few descriptions to check
    print(f"\nFirst 3 sequence descriptions:")
    for i, record in enumerate(sequences[:3]):
        print(f"{i+1}. {record.description}")
    
    # parse dates and calculate distances
    data = []
    for idx, record in enumerate(sequences):
        description = record.description
        
        # format: >MF599514.1|Sierra Leone|20-May-2015
        # split by pipe
        parts = description.split('|')
        
        if len(parts) >= 3:
            accession = parts[0].strip().replace('>', '')
            country = parts[1].strip()
            date_str = parts[2].strip()
        elif len(parts) == 2:
            accession = parts[0].strip().replace('>', '')
            country = None
            date_str = parts[1].strip()
        else:
            accession = record.id
            country = None
            date_str = None
        
        seq_str = str(record.seq)
        try:
            jc_distance = jukes_cantor(reference_seq, seq_str)
        except Exception as e:
            print(f"Warning: Could not calculate distance for sequence {idx}: {e}")
            jc_distance = np.nan
        
        data.append({
            'accession': accession,
            'date_str': date_str,
            'country': country,
            'jc_distance': jc_distance,
            'is_reference': (idx == 0)
        })
    
    df = pd.DataFrame(data)
    
    # parse dates handle format 20-May-2015
    print("\nParsing dates...")
    
    def parse_date_ebola_zika(date_str):
        """Parse dates in DD-Mon-YYYY format"""
        if pd.isna(date_str) or date_str is None or date_str == '':
            return pd.NaT
        
        date_str = str(date_str).strip()
        
        # try different formats
        formats = [
            '%d-%b-%Y',      # 20-May-2015
            '%d-%B-%Y',      # 20-May-2015 (full month)
            '%Y-%m-%d',      # 2015-05-20
            '%d/%b/%Y',      # 20/May/2015
            '%b-%Y',         # May-2015
            '%B-%Y',         # May-2015
            '%Y',            # 2015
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
    
    df['date'] = df['date_str'].apply(parse_date_ebola_zika)
    
    # check parsing success
    valid_dates = df['date'].notna().sum()
    print(f"Successfully parsed {valid_dates} out of {len(df)} dates")
    
    if valid_dates == 0:
        print(f"ERROR: No dates could be parsed for {virus_name}!")
        print("First few date strings:")
        print(df['date_str'].head(10))
        return None, None, len(reference_seq)
    
    # calculate days since earliest sample
    earliest_date = df['date'].min()
    df['days_since_start'] = (df['date'] - earliest_date).dt.days
    
    print(f"Earliest date: {earliest_date}")
    print(f"Latest date: {df['date'].max()}")
    print(f"Time span: {df['days_since_start'].max()} days")
    
    # remove NaN values
    df_clean = df.dropna(subset=['days_since_start', 'jc_distance'])
    
    # decide whether to include reference in regression
    if include_reference:
        df_regression = df_clean
        print(f"Including reference in regression")
    else:
        # exclude the reference (first sequence) from regression
        df_regression = df_clean[~df_clean['is_reference']]
        print(f"Excluding reference from regression")
        print(f"(Reference has high baseline diversity)")
    
    print(f"Data points for regression: {len(df_regression)}")
    
    if len(df_regression) < 2:
        print(f"ERROR: Not enough data points for regression")
        return None, None, len(reference_seq)
    
    # perform linear regression
    print(f"\nPerforming linear regression...")
    try:
        coefficients = np.polyfit(df_regression['days_since_start'], 
                                df_regression['jc_distance'], 1)
        slope = coefficients[0]
        intercept = coefficients[1]
        
        print(f"Linear regression: y = {slope:.6f}x + {intercept:.6f}")
        
        # calculate mutation rates
        per_genome_per_day = slope
        per_nt_per_day = slope / len(reference_seq)
        
        print(f"\n{'─' * 60}")
        print(f"RESULTS FOR {virus_name}")
        print(f"{'─' * 60}")
        print(f"Mutation rate per genome per day: {per_genome_per_day:.6f}")
        print(f"Mutation rate per nucleotide per day: {per_nt_per_day:.9f}")
        
        # calculate R-squared
        y_pred = slope * df_regression['days_since_start'] + intercept
        ss_res = np.sum((df_regression['jc_distance'] - y_pred) ** 2)
        ss_tot = np.sum((df_regression['jc_distance'] - df_regression['jc_distance'].mean()) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        print(f"R² value: {r_squared:.4f}")
        
        # create plot
        plt.figure(figsize=(12, 7))
        
        # plot all points including reference if found
        plt.scatter(df_clean['days_since_start'], df_clean['jc_distance'], 
                alpha=0.5, s=50, edgecolors='black', linewidth=0.5, 
                label='Samples', color='steelblue')
        
        # highlight reference if excluded from regression
        if not include_reference:
            ref_data = df_clean[df_clean['is_reference']]
            if len(ref_data) > 0:
                plt.scatter(ref_data['days_since_start'], ref_data['jc_distance'],
                        s=150, marker='*', color='red', edgecolors='black',
                        linewidth=1.5, label='Reference (excluded from fit)', zorder=5)
        
        # plot regression line
        x_line = np.linspace(df_clean['days_since_start'].min(), 
                            df_clean['days_since_start'].max(), 100)
        y_line = slope * x_line + intercept
        plt.plot(x_line, y_line, 'r-', linewidth=2.5, 
                label=f'y = {slope:.4f}x + {intercept:.4f}\nR² = {r_squared:.4f}')
        
        plt.xlabel('Days since first sample', fontsize=13, fontweight='bold')
        plt.ylabel('JC corrected genetic distance', fontsize=13, fontweight='bold')
        plt.title(f'{virus_name} Genetic Distance Over Time', 
                fontsize=15, fontweight='bold', pad=20)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        # save plot
        filename = f"problem2_{virus_name.lower().replace(' ', '_')}"
        plt.savefig(f'{filename}.svg', format='svg', dpi=300, bbox_inches='tight')
        plt.savefig(f'{filename}.png', format='png', dpi=300, bbox_inches='tight')
        print(f"Figures saved as {filename}.svg and {filename}.png")
        plt.show()
        
        return per_genome_per_day, per_nt_per_day, len(reference_seq)
        
    except Exception as e:
        print(f"ERROR during regression: {e}")
        import traceback
        traceback.print_exc()
        return None, None, len(reference_seq)

# analyse Ebola virus,excluding reference from regression
print("\n\n")
ebola_per_genome_per_day, ebola_per_nt_per_day, ebola_length = \
    analyse_virus_mutation_rate("data/p2-ebola-viruses.fasta", "Ebola", include_reference=False)

# analyse Zika virus,excluding reference from regression
print("\n\n")
zika_per_genome_per_day, zika_per_nt_per_day, zika_length = \
    analyse_virus_mutation_rate("data/p2-zika-viruses.fasta", "Zika", include_reference=False)

print("\n\n" + "=" * 80)
print("SUMMARY COMPARISON")
print("=" * 80)

if ebola_per_genome_per_day and zika_per_genome_per_day:  
    print(f"\nEbola:")
    print(f"  Genome length: {ebola_length} bp")
    print(f"  Per genome per day: {ebola_per_genome_per_day:.6f}")
    print(f"  Per nucleotide per day: {ebola_per_nt_per_day:.9f}")
    
    print(f"\nZika:")
    print(f"  Genome length: {zika_length} bp")
    print(f"  Per genome per day: {zika_per_genome_per_day:.6f}")
    print(f"  Per nucleotide per day: {zika_per_nt_per_day:.9f}")


if ebola_per_genome_per_day and zika_per_genome_per_day:
    print(f"\nResults")
    print(f"ebola_per_genome_per_day = {ebola_per_genome_per_day:.6f}")
    print(f"ebola_per_nt_per_day = {ebola_per_nt_per_day:.9f}")
    print(f"zika_per_genome_per_day = {zika_per_genome_per_day:.6f}")
    print(f"zika_per_nt_per_day = {zika_per_nt_per_day:.9f}")
