import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import SeqIO
from helper_functions import local_alignment, create_blosum_scoring
from mainfile import retrieve_nucleotide_seq, extract_spike_protein
from Bio import Entrez

def load_aminoacid_properties():
    """Load amino acid type classifications (hydrophobic, polar, charged)"""
    aa_props = pd.read_csv('data/aminoacid_properties.csv')
    # dictionary to map amino acid to type
    aa_to_type = dict(zip(aa_props['aminoacid'], aa_props['polarity'])) 
    return aa_to_type

def create_ek1_scoring_function(aa_to_type):
    """
    Create a scoring function for EK1 binding motif alignment
    scoring function checks for 
    -no amino acids are missing 
    -focuses on hydrophobic matches
    
    notes:
    - hydrophobic (h) matches are most important = +10
    - polar (p) matches = +5
    - Charged (c) matches are least important = +3
    - Mismatches are heavily penalized = -20
    - Gaps are extremely penalized to prevent indels = -100
    """
    def scoring_function(aa1, aa2):
        # handle gaps with extreme penalty
        if aa1 == '-' or aa2 == '-':
            return -100
        
        # obtain sequence types for both amino acids
        type1 = aa_to_type.get(aa1.upper(), None)
        type2 = aa_to_type.get(aa2.upper(), None)
        
        # otherwise penalise if sequence type is not found
        if type1 is None or type2 is None:
            return -20
        
        # match based on importance of matches
        if type1 == type2:
            if type1 == 'h':  
                return 10
            elif type1 == 'p':  # polar match
                return 5
            elif type1 == 'c':  # charged match
                return 3
        
        # if mismatch
        return -20
    
    return scoring_function

def convert_sequence_to_types(sequence, aa_to_type):
    """Convert amino acid sequence to type sequence (h/p/c)"""
    return ''.join([aa_to_type.get(aa.upper(), 'X') for aa in sequence])
def analyse_ek1_binding(spike_protein, virus_name, aa_to_type, scoring_func):
    """
    Find EK1 binding motif in spike protein.
    
    Returns: dict with alignment results and position information
    """
    motif_pattern = 'hpphcpc' * 6
    
    print(f"\n{'='*70}")
    print(f"Analyzing EK1 binding for {virus_name}")
    print(f"{'='*70}")
    print(f"Spike protein length: {len(spike_protein)} aa")
    print(f"EK1 motif pattern: {motif_pattern} ({len(motif_pattern)} types)")
    
    # focus on heptad repeat region (positions 800-1200)
    search_start = 800
    search_end = 1200
    search_region = spike_protein[search_start:search_end]
    
    # convert to type sequence BEFORE alignment
    spike_types = convert_sequence_to_types(search_region, aa_to_type)
    
    # perform local alignment on TYPE sequences
    align1, align2, score = local_alignment(motif_pattern, spike_types, scoring_func)
    
    print(f"\nAlignment score: {score:.1f}")
    print(f"Aligned region length: {len(align1)} positions")
    
    # find position in the search region (type sequence)
    align2_no_gaps = align2.replace('-', '')
    try:
        start_pos_in_region = spike_types.index(align2_no_gaps)
        end_pos_in_region = start_pos_in_region + len(align2_no_gaps)
    except ValueError:
        # if exact match not found, estimate
        start_pos_in_region = 0
        end_pos_in_region = len(align2_no_gaps)
    
    # adjust positions to account for search_start offset
    start_pos = search_start + start_pos_in_region
    end_pos = search_start + end_pos_in_region
    
    print(f"Binding motif position: {start_pos}-{end_pos}")
    
    # calculate match statistics
    matches = sum(1 for a, b in zip(align1, align2) if a == b and a != '-')
    total = len([c for c in align1 if c != '-'])  # Count non-gap positions
    match_percent = (matches / total * 100) if total > 0 else 0
    
    print(f"Matches: {matches}/{total} ({match_percent:.1f}%)")
    print(f"\nMotif alignment (first 50 positions):")
    print(f"Pattern: {align1[:50]}...")
    print(f"Spike:   {align2[:50]}...")
    
    # extract actual amino acid sequence at binding site
    binding_sequence = spike_protein[start_pos:end_pos]
    
    return {
        'score': score,
        'start_pos': start_pos,
        'end_pos': end_pos,
        'matches': matches,
        'total': total,
        'match_percent': match_percent,
        'align1': align1,
        'align2': align2,
        'binding_sequence': binding_sequence
    }
def plot_binding_motifs(sars1_result, sars2_result, sars1_length, sars2_length):
    """
    Visualize EK1 binding motif positions in both spike proteins.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6))
    
    # SARS-CoV-1
    ax1.plot([0, sars1_length], [0, 0], 'k-', linewidth=2, label='Spike protein')
    ax1.barh(0, sars1_result['end_pos'] - sars1_result['start_pos'], 
            left=sars1_result['start_pos'], height=0.3, 
            color='red', alpha=0.7, label='EK1 binding motif')
    ax1.set_xlim(-50, max(sars1_length, sars2_length) + 50)
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_xlabel('Position (amino acids)', fontsize=11)
    ax1.set_title(f'SARS-CoV-1 Spike Protein (Score: {sars1_result["score"]:.1f}, Match: {sars1_result["match_percent"]:.1f}%)', 
                fontsize=12, fontweight='bold')
    ax1.set_yticks([])
    ax1.legend(loc='upper right')
    ax1.grid(axis='x', alpha=0.3)
    ax1.axvline(sars1_result['start_pos'], color='red', linestyle='--', alpha=0.5)
    ax1.axvline(sars1_result['end_pos'], color='red', linestyle='--', alpha=0.5)
    ax1.text(sars1_result['start_pos'] + (sars1_result['end_pos'] - sars1_result['start_pos'])/2, 
            0.35, f"{sars1_result['start_pos']}-{sars1_result['end_pos']}", 
            ha='center', fontsize=9)
    
    # SARS-CoV-2
    ax2.plot([0, sars2_length], [0, 0], 'k-', linewidth=2, label='Spike protein')
    ax2.barh(0, sars2_result['end_pos'] - sars2_result['start_pos'], 
            left=sars2_result['start_pos'], height=0.3, 
            color='blue', alpha=0.7, label='EK1 binding motif')
    ax2.set_xlim(-50, max(sars1_length, sars2_length) + 50)
    ax2.set_ylim(-0.5, 0.5)
    ax2.set_xlabel('Position (amino acids)', fontsize=11)
    ax2.set_title(f'SARS-CoV-2 Spike Protein (Score: {sars2_result["score"]:.1f}, Match: {sars2_result["match_percent"]:.1f}%)', 
                fontsize=12, fontweight='bold')
    ax2.set_yticks([])
    ax2.legend(loc='upper right')
    ax2.grid(axis='x', alpha=0.3)
    ax2.axvline(sars2_result['start_pos'], color='blue', linestyle='--', alpha=0.5)
    ax2.axvline(sars2_result['end_pos'], color='blue', linestyle='--', alpha=0.5)
    ax2.text(sars2_result['start_pos'] + (sars2_result['end_pos'] - sars2_result['start_pos'])/2, 
            0.35, f"{sars2_result['start_pos']}-{sars2_result['end_pos']}", 
            ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('problem-bonus.png', dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to 'problem-bonus.png'")
    plt.close()

def compare_binding_motifs(sars1_result, sars2_result):
    """
    Compare the actual amino acid sequences of the binding motifs.
    """
    seq1 = sars1_result['binding_sequence']
    seq2 = sars2_result['binding_sequence']
    
    print(f"\n{'='*70}")
    print("BINDING MOTIF COMPARISON")
    print(f"{'='*70}")
    print(f"\nSARS-CoV-1 motif: {seq1}")
    print(f"SARS-CoV-2 motif: {seq2}")
    
    # calculate similarity
    min_len = min(len(seq1), len(seq2))
    matches = sum(1 for i in range(min_len) if seq1[i] == seq2[i])
    similarity = (matches / min_len * 100) if min_len > 0 else 0
    
    print(f"\nDirect sequence similarity: {matches}/{min_len} ({similarity:.1f}%)")
    
    return similarity

def main():
    """
    Main analysis pipeline for EK1 drug binding.
    """
    # load amino acid properties
    aa_to_type = load_aminoacid_properties()
    
    # create EK1-specific scoring function
    ek1_scoring = create_ek1_scoring_function(aa_to_type)
    
    # load SARS-CoV-1 spike protein
    print("\nLoading SARS-CoV-1 genome...")
    sars1_record = SeqIO.read("data/sars_cov_2.fa", "fasta")
    # fetch SARS-CoV-1 from the accession code
    Entrez.email = "jessica.phung1@student.unsw.edu.au"
    
    # get SARS-CoV-1,Human-SARS
    print("\nRetrieving SARS-CoV-1 spike protein...")
    sars1_genome = retrieve_nucleotide_seq("NC_004718")
    sars1_spike = extract_spike_protein(sars1_genome)
    
    # load SARS-CoV-2, spike protein 
    print("\nLoading SARS-CoV-2 spike protein...")
    sars2_record = SeqIO.read("data/sars_cov_2.fa", "fasta")
    spike_start = 21562
    spike_end = 25384
    spike_nucleotide_seq = sars2_record.seq[spike_start:spike_end]
    if len(spike_nucleotide_seq) % 3 != 0:
        remainder = len(spike_nucleotide_seq) % 3
        spike_nucleotide_seq = spike_nucleotide_seq[:len(spike_nucleotide_seq) - remainder]
    sars2_spike = str(spike_nucleotide_seq.translate())
    if sars2_spike.endswith('*'):
        sars2_spike = sars2_spike[:-1]
    
    # analyse EK1 binding for both viruses
    sars1_result = analyse_ek1_binding(sars1_spike, "SARS-CoV-1", aa_to_type, ek1_scoring)
    sars2_result = analyse_ek1_binding(sars2_spike, "SARS-CoV-2", aa_to_type, ek1_scoring)
    
    # compare binding motifs
    binding_motif_similarity = compare_binding_motifs(sars1_result, sars2_result)
    
    # plot results
    plot_binding_motifs(sars1_result, sars2_result, len(sars1_spike), len(sars2_spike))
    
    # determine if binding is present
    # if score is positive and reasonably high this indicates binding motif is present
    # threshold based on scoring functionS
    binding_motif_present = sars2_result['score'] > 100  
    
    print(f"\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")
    print(f"\nBinding motif present in SARS-CoV-2: {binding_motif_present}")
    print(f"Binding motif similarity: {binding_motif_similarity:.1f}%")
    
    # literature evidence to support conclusion
    EK1_drug_efficacy = """
    Xia, S. et al. (2020). "Inhibition of SARS-CoV-2 infection by a highly potent pan-coronavirus 
    fusion inhibitor targeting its spike protein." Cell Research, 30(5), 343-355.
    
    Chen, K. et al. (2023). "Therapeutic strategies for COVID-19: progress and lessons learned." 
    Nature Reviews Drug Discovery, 22(4), 287-318.

    """
    
    return {
        'binding_motif_present': binding_motif_present,
        'binding_motif_similarity': binding_motif_similarity,
        'EK1_drug_efficacy': EK1_drug_efficacy
    }

if __name__ == "__main__":
    results = main()
    
    # store results in variables
    binding_motif_present = results['binding_motif_present']
    binding_motif_similarity = results['binding_motif_similarity']
    EK1_drug_efficacy = results['EK1_drug_efficacy']
    
    print(f"\nVariables saved:")
    print(f"binding_motif_present = {binding_motif_present}")
    print(f"binding_motif_similarity = {binding_motif_similarity:.1f}%")
    print(f"EK1_drug_efficacy = {EK1_drug_efficacy}")