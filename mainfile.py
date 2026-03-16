import numpy as np
from Bio import Entrez, SeqIO
from Bio.Align import substitution_matrices 
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from helper_functions import global_alignment, local_alignment, create_blosum_scoring

import sys
sys.path.append(".")

Entrez.email = "jessica.phung1@student.unsw.edu.au"

accession_codes = {
    # 6 known human coronaviruses
    "Human-SARS": "NC_004718",          
    "Human-MERS": "NC_019843",          
    "Human-HCoV-OC43": "NC_006213",     
    "Human-HCoV-229E": "NC_002645",    
    "Human-HCoV-NL63": "NC_005831",     
    "Human-HCoV-HKU1": "NC_006577",     
    
    # Bat coronaviruses (potential reservoir species)
    "Bat-CoV MOP1": "EU420138",
    "Bat-CoV HKU8": "NC_010438",
    "Bat-CoV HKU2": "NC_009988",
    "Bat-CoV HKU5": "NC_009020",
    "Bat-CoV RaTG13": "MN996532",       # note: 96% similar to SARS-CoV-2
    "Bat-CoV-ENT": "NC_003045",
    
    # Other animal coronaviruses (zoonotic origins)
    "Hedgehog-CoV 2012-174/GER/2012": "NC_039207",
    "Pangolin-CoV MP789": "MT121216",   # note: similar to SARS-CoV-2
    "Rabbit-CoV HKU14": "NC_017083",
    "Duck-CoV isolate DK/GD/27/2014": "NC_048214",
    "Feline infectious peritonitis virus": "NC_002306",
    "Giraffe-CoV US/OH3/2003": "EF424623",
    "Murine-CoV MHV/BHKR_lab/USA/icA59_L94P/2012": "KF268338",
    "Equine-CoV Obihiro12-2": "LC061274",
}

# note: must start with ATG (start codon) and end with a stop codon
# strand: 1 = forward/positive strand, -1 = reverse/negative strand
orf_candidates = {
    "ORF-1": (1, 11995, 13483),  
    "ORF-2": (1, 26792, 27191),   
    "ORF-3": (1, 23650, 25384),   
    "ORF-4": (-1, 421, 667),     
    "ORF-5": (1, 9133, 13483), 
}   

# helper function for sequence similarity
def calculate_identity(align1, align2):
    # make sure same sequence length
    if len(align1) != len(align2):
        raise ValueError("Aligned sequences must have the same length")
    
    # count exact matches (excluding gap positions)
    matches = sum(1 for a, b in zip(align1, align2) if a == b and a != "-")
    
    # count positions where neither sequence has a gap
    valid_positions = sum(1 for a, b in zip(align1, align2) if a != "-" and b != "-")
    
    # count gaps in each sequence
    gaps_seq1 = align1.count("-")
    gaps_seq2 = align2.count("-")
    
    # calculate actual sequence lengths (excluding gaps)
    len_seq1 = len(align1) - gaps_seq1
    len_seq2 = len(align2) - gaps_seq2
    
    # calculate identity as percentage of aligned positions
    identity_valid = (matches / valid_positions * 100) if valid_positions > 0 else 0
    
    # calculate identity as percentage of shorter sequence
    # method is more stringent and accounts for length differences
    identity_shorter = (matches / min(len_seq1, len_seq2) * 100) if min(len_seq1, len_seq2) > 0 else 0
    
    return {
        "matches": matches,
        "valid_positions": valid_positions,
        "seq1_length": len_seq1,
        "seq2_length": len_seq2,
        "identity_valid": identity_valid,
        "identity_shorter": identity_shorter,
    }


def load_sars_cov2_genome():
    print("\nLoading SARS-CoV-2 genome...")
    record = SeqIO.read("data/sars_cov_2.fa", "fasta")
    print(f"Genome loaded: {len(record.seq):,} nucleotides")
    return record


def load_corona_virus_sequences():
    print("\n" + "="*70)
    print("Loading SARS-CoV-2 spike protein...")
    print("="*70)
    
    # load genome
    record = SeqIO.read("data/sars_cov_2.fa", "fasta")
    print(f"Genome successfully loaded: {len(record.seq):,} nucleotides")

    # spike protein coordinates in SARS-CoV-2 genome from previous genome annotations
    spike_start = 21562
    spike_end = 25384
    spike_nucleotide_seq = record.seq[spike_start:spike_end]
    print(f"Spike CDS successfully extracted: {len(spike_nucleotide_seq)} nucleotides")
    
    # sequence length must be divisible by 3 for proper translation
    if len(spike_nucleotide_seq) % 3 != 0:
        remainder = len(spike_nucleotide_seq) % 3
        trim_length = len(spike_nucleotide_seq) - remainder
        spike_nucleotide_seq = spike_nucleotide_seq[:trim_length]
        print(f"Trimmed to {len(spike_nucleotide_seq)} nucleotides")

    # translate proteins
    spike_protein = spike_nucleotide_seq.translate()
    spike_str = str(spike_protein)
    
    # remove terminal stop codon(*) as stop codons signal end of translation but aren't part of the protein
    if spike_str.endswith('*'):
        spike_str = spike_str[:-1]
    
    print(f"Spike protein translated: {len(spike_str)} aa")
    print(f"First 50 aa: {spike_str[:50]}...")
    return spike_str


def extract_spike_protein(record):
    # iterate through all annotated features in the genome
    for feature in record.features:
        # look at coding sequence
        if feature.type == "CDS":
            # look for gene qualifier with name "S"
            if "gene" in feature.qualifiers and "S" in feature.qualifiers["gene"]:
                spike_nucleotide_seq = feature.extract(record.seq)
                spike_protein = str(spike_nucleotide_seq.translate())
                return spike_protein[:-1] if spike_protein.endswith('*') else spike_protein
            
            # look for product name containing "spike"
            if "product" in feature.qualifiers:
                product_name = feature.qualifiers["product"][0].lower()
                if "spike" in product_name or product_name == "s":
                    spike_nucleotide_seq = feature.extract(record.seq)
                    spike_protein = str(spike_nucleotide_seq.translate())
                    return spike_protein[:-1] if spike_protein.endswith('*') else spike_protein
    
    return None


def retrieve_nucleotide_seq(accession):
    try:
        # fetch record from nucleotide database via GenBank format
        handle = Entrez.efetch(db="nucleotide", id=accession, rettype="gb", retmode="text")
        record = SeqIO.read(handle, "genbank")
        handle.close()
        print(f"Successfully retrieved: {len(record.seq):,} bp")
        return record
    except Exception as e:
        print(f"Failed to retrieve {accession}: {e}")
        return None


def extract_orf_sequence(genome_record, strand, start, end):
    # convert to 0-based indexing 
    start_idx = start - 1
    end_idx = end
    
    # extract sequence based on strand direction
    if strand == 1:
        # forward strand
        nucleotide_seq = genome_record.seq[start_idx:end_idx]
    else:
        # reverse 
        nucleotide_seq = genome_record.seq[start_idx:end_idx].reverse_complement()
    
    # try all 3 reading frames to find best translation
    best_protein = None
    min_stops = float('inf')
    
    for frame in range(3):
        # start from different position for each frame
        frame_seq = nucleotide_seq[frame:]
        
        # trim to make length divisible by 3
        if len(frame_seq) % 3 != 0:
            trim_length = len(frame_seq) - (len(frame_seq) % 3)
            frame_seq = frame_seq[:trim_length]
        
        # skip if sequence too short to be meaningful
        if len(frame_seq) < 30:
            continue
        
        protein_seq = str(frame_seq.translate())
        
        # count internal stop codons (excluding terminal one)
        # more internal stops = likely wrong frame or non-coding
        internal_stops = protein_seq[:-1].count('*') if len(protein_seq) > 1 else protein_seq.count('*')
        
        # track frame with fewest stops
        if internal_stops < min_stops:
            min_stops = internal_stops
            best_protein = protein_seq
    
    # fallback to frame 0 if something went wrong
    if best_protein is None:
        if len(nucleotide_seq) % 3 != 0:
            trim_length = len(nucleotide_seq) - (len(nucleotide_seq) % 3)
            nucleotide_seq = nucleotide_seq[:trim_length]
        best_protein = str(nucleotide_seq.translate())
    
    # remove terminal stop codon
    return best_protein[:-1] if best_protein.endswith('*') else best_protein


def find_closest_related_viruses(sars_cov2_spike, spike_proteins):
    
    print("\n" + "="*70)
    print("Finding closest relatives to SARS-CoV-2...")
    print("="*70)
    
    # -positive scores for common substitutions 
    # -negative scores for rare substitutions
    # -gap penalties for insertions/deletions
    blosum62_scoring = create_blosum_scoring("BLOSUM62")
    alignment_scores = {}
    
    print("\nAligning all coronaviruses to SARS-CoV-2...\n")

    # align SARS-CoV-2 spike with each other coronavirus spike
    for name, spike in spike_proteins.items():
        if name == "SARS-CoV-2":
            continue  # skip self-comparison
        
        print(f"Aligning: {name:<45s}...", end=" ")
        
        # perform global alignment
        align1, align2, score = global_alignment(sars_cov2_spike, spike, blosum62_scoring)
        
        # calculate identity percentage
        identity_data = calculate_identity(align1, align2)

        # save results
        alignment_scores[name] = {
            "score": score,
            "identity_shorter": identity_data["identity_shorter"],
            "matches": identity_data["matches"],
            "seq1_length": len(sars_cov2_spike),
            "seq2_length": len(spike)
        }
        print(f"Score: {score:8.1f}, Identity: {identity_data['identity_shorter']:5.2f}%")

    # sort by alignment score (higher = more similar)
    sorted_scores = sorted(alignment_scores.items(), key=lambda x: x[1]["score"], reverse=True)
    
    # return top 3 most similar viruses
    three_closest = [name for name, _ in sorted_scores[:3]]
    
    return three_closest


def normalize_gene_name(gene_name):
    gene_lower = gene_name.lower()
    
    # ORF1ab polyprotein (largest gene, gets cleaved into multiple proteins)
    if 'orf1ab' in gene_lower or gene_name in ['ORF1ab', 'orf1ab']:
        return 'ORF1ab (polyprotein)'
    
    # spike protein (cell entry)
    if gene_lower == 's' or 'spike' in gene_lower:
        return 'spike protein'
    
    # membrane protein (viral assembly)
    if gene_lower == 'm' or 'membrane' in gene_lower:
        return 'membrane protein'
    
    # envelope protein (viral assembly)
    if gene_lower == 'e' or 'envelope' in gene_lower:
        return 'envelope protein'
    
    # nucleocapsid protein (RNA packaging)
    if gene_lower == 'n' or 'nucleocapsid' in gene_lower:
        return 'nucleocapsid protein'
    
    # ORF3a (accessory protein)
    if 'orf3a' in gene_lower or gene_lower == '3a':
        return 'ORF3a'
    
    # ORF6 (interferon antagonist)
    if 'orf6' in gene_lower or gene_lower == '6':
        return 'ORF6'
    
    # ORF7a/7b (accessory proteins)
    if 'orf7a' in gene_lower or gene_lower == '7a':
        return 'ORF7a'
    if 'orf7b' in gene_lower or gene_lower == '7b':
        return 'ORF7b'
    
    # ORF8 (immune evasion)
    if 'orf8' in gene_lower or gene_lower == '8':
        return 'ORF8'
    
    # ORF10 (function unknown)
    if 'orf10' in gene_lower or gene_lower == '10':
        return 'ORF10'
    
    # else use found name
    return gene_name


def analyze_orf_coordinates(orf_name, strand, start, end):
    
    # using known SARS-CoV-2 gene coordinates (from reference genome annotation)
    known_genes = {
        'ORF1ab': (266, 21555),         # polyprotein (replication/transcription)
        'S (spike)': (21563, 25384),     # spike protein
        'ORF3a': (25393, 26220),         # accessory protein
        'E (envelope)': (26245, 26472),  # envelope protein
        'M (membrane)': (26523, 27191),  # membrane protein
        'ORF6': (27202, 27387),          # accessory protein
        'ORF7a': (27394, 27759),         # accessory protein
        'ORF8': (27894, 28259),          # accessory protein
        'N (nucleocapsid)': (28274, 29533),  # nucleocapsid protein
        'ORF10': (29558, 29674)          # hypothetical protein
    }
    
    overlap_info = []
    
    # check overlap with each known gene
    for gene_name, (gene_start, gene_end) in known_genes.items():
        # calculate overlapping region
        overlap_start = max(start, gene_start)
        overlap_end = min(end, gene_end)
        
        # check if there is actual overlap
        if overlap_start < overlap_end:
            overlap_len = overlap_end - overlap_start
            orf_len = end - start
            percent_overlap = (overlap_len / orf_len) * 100
            
            # only report significant overlaps (>20%)
            if percent_overlap > 20:
                overlap_info.append((gene_name, percent_overlap, overlap_len))
    
    return overlap_info


def run_miniblast(sars_cov2_genome, scoring_func):
    print("\n" + "="*70)
    print("RUNNING MINIBLAST ANALYSIS")
    print("="*70)
    
    # using three closest relatives as reference database
    three_closest = ["Bat-CoV RaTG13", "Pangolin-CoV MP789", "Human-SARS"]
    reference_database = build_reference_database(three_closest)
    
    orf_matches = {}
    
    # score of 200 means the alignment is
    # unlikely to occur by chance and suggests true homology.
    SIGNIFICANCE_THRESHOLD = 200
    
    # analyze each ORF candidate
    for orf_name, (strand, start, end) in orf_candidates.items():
        print(f"\n{'='*70}")
        print(f"Analyzing: {orf_name} (strand {'+' if strand == 1 else '-'}, pos {start:,}-{end:,})")
        print(f"{'='*70}")
        
        # check coordinate overlap with known genes
        overlaps = analyze_orf_coordinates(orf_name, strand, start, end)
        if overlaps:
            print(f"Coordinate analysis - overlaps with:")
            for gene, percent, length in overlaps:
                print(f"  {gene}: {percent:.1f}% overlap ({length:,} bp)")
        
        # extract and translate the ORF
        orf_protein = extract_orf_sequence(sars_cov2_genome, strand, start, end)
        print(f"ORF protein length: {len(orf_protein)} aa")
        
        # quality check for internal stop codons incase of bad translation
        stop_count = orf_protein.count('*')
        if stop_count > 0:
            print(f"⚠ {stop_count} internal stop codons found")
        
        print(f"First 30 aa: {orf_protein[:30]}...")
        
        matches_list = []
        
        # BLAST search, align ORF against all proteins in reference database
        for ref_entry in reference_database:
            # perform local alignment 
            align1, align2, score = local_alignment(orf_protein, ref_entry['protein'], scoring_func)
            
            # keep significant matches only
            if score >= SIGNIFICANCE_THRESHOLD:
                # calculate sequence identity
                matches = sum(1 for a, b in zip(align1, align2) if a == b and a != "-")
                identity = (matches / len(align1) * 100) if len(align1) > 0 else 0
                
                # normalize gene name for consistent output
                normalized_gene = normalize_gene_name(ref_entry['gene'])
                
                matches_list.append({
                    'virus': ref_entry['virus'],
                    'gene': ref_entry['gene'], 
                    'gene_display': normalized_gene,
                    'score': score,
                    'identity': identity,
                    'align_len': len(align1),
                    'ref_len': ref_entry['length']
                })
        
        # sort matches by score 
        matches_list.sort(key=lambda x: x['score'], reverse=True)
        
        # sort and output results
        if matches_list:
            print(f"\nTop matches (score >= {SIGNIFICANCE_THRESHOLD}):")
            print(f"  {'Gene':<35} {'Virus':<25} {'Score':>8} {'Identity':>9} {'AlignLen':>9}")
            for i, m in enumerate(matches_list[:5], 1):  # Show top 5
                print(f"  {m['gene_display']:<35} {m['virus']:<25} {m['score']:>8.0f} {m['identity']:>8.1f}% {m['align_len']:>9}")
            
            # store best match
            best_match = matches_list[0]
            print(f"\nBEST MATCH: {best_match['gene_display']} from {best_match['virus']}")
            print(f"  Score: {best_match['score']:.0f}, Identity: {best_match['identity']:.1f}%")
            
            orf_matches[orf_name] = {
                'closest-organism': best_match['virus'],
                'homologous-gene': best_match['gene_display']
            }
        else:
            # no significant match,  likely not a real gene
            print(f"\nNO SIGNIFICANT MATCH (all scores < {SIGNIFICANCE_THRESHOLD})")
            print(f"  This ORF is deemed not a real gene")
            orf_matches[orf_name] = {
                'closest-organism': None,
                'homologous-gene': None
            }
    
    return orf_matches


def build_reference_database(three_closest_references):
    print("\n" + "="*70)
    print("BUILDING REFERENCE DATABASE")
    print("="*70)
    
    database = []
    
    for virus_name in three_closest_references:
        accession = accession_codes.get(virus_name)
        if not accession:
            continue
        
        print(f"\nProcessing: {virus_name} ({accession})")
        record = retrieve_nucleotide_seq(accession)
        
        if record:
            cds_count = 0
            
            # extract all protein-coding sequences (CDS features)
            for feature in record.features:
                if feature.type == "CDS":
                    # get gene name from annotations
                    gene_name = None
                    if "gene" in feature.qualifiers:
                        gene_name = feature.qualifiers["gene"][0]
                    elif "product" in feature.qualifiers:
                        gene_name = feature.qualifiers["product"][0]
                    
                    if gene_name:
                        try:
                            # extract and translate to protein
                            nucleotide_seq = feature.extract(record.seq)
                            protein_seq = str(nucleotide_seq.translate())
                            
                            # remove terminal stop codon
                            if protein_seq.endswith('*'):
                                protein_seq = protein_seq[:-1]
                            
                            # add to database
                            database.append({
                                'virus': virus_name,
                                'gene': gene_name,
                                'protein': protein_seq,
                                'length': len(protein_seq)
                            })
                            cds_count += 1
                        except:
                            # skip if translation fails
                            pass
            
            print(f"Extracted {cds_count} proteins")
    
    print(f"\nDATABASE COMPLETE: {len(database)} protein sequences")
    return database


def main():
    """
    1. load SARS-CoV-2 spike protein
    2. download and extract spike proteins from related coronaviruses
    3. perform phylogenetic analysis to find closest relatives
    4. run MiniBLAST to identify ORF candidates
    5. output results
    """

    # 1. load SARS-CoV-2 spike protein
    sars_cov2_spike = load_corona_virus_sequences()
    spike_proteins = {"SARS-CoV-2": sars_cov2_spike}
    
    print("\n" + "="*70)
    print("Loading coronavirus sequences...")
    print("="*70)
    
    # 2. download and extract spike proteins from all related viruses
    for name, accession in accession_codes.items():
        print(f"\n{name} ({accession}):")
        record = retrieve_nucleotide_seq(accession)
        if record:
            spike = extract_spike_protein(record)
            if spike:
                spike_proteins[name] = spike
                print(f"Spike extracted: {len(spike)} aa")
    
    print(f"\nLoaded {len(spike_proteins)} spike proteins")
    
    # 3. find closest relatives
    three_closest = find_closest_related_viruses(sars_cov2_spike, spike_proteins)
    
    print("\n" + "="*70)
    print("THREE CLOSEST RELATIVES:")
    for i, name in enumerate(three_closest, 1):
        print(f"  {i}. {name}")
    print("="*70)
    
    # 4. load complete genome and analyze ORF candidates
    sars_cov2_genome = load_sars_cov2_genome()
    scoring_func = create_blosum_scoring("BLOSUM62")
    
    # 5. run MiniBLAST to identify genes
    orf_matches = run_miniblast(sars_cov2_genome, scoring_func)
    
    # 6. display final results
    print("\n" + "="*70)
    print("MINIBLAST RESULTS")
    print("="*70)
    print("\norf_matches = {")
    for orf_name, match in orf_matches.items():
        print(f"    '{orf_name}': {{")
        print(f"        'closest-organism': {repr(match['closest-organism'])},")
        print(f"        'homologous-gene': {repr(match['homologous-gene'])}")
        print(f"    }},")
    print("}")
    


if __name__ == "__main__":
    main()

