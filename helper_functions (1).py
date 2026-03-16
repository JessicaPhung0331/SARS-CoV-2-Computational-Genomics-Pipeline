import numpy as np

def jukes_cantor(reference_sequence: str, distant_sequence: str) -> float:
    """The Jukes-Cantor correction for estimating genetic distances
    calculated with Hamming distance.
    Should return genetic distance with the same unit as if not corrected.

    Parameters
    ----------
    reference_sequence: str
        A string of nucleotides in a sequence used as a reference
        in an alignment with other (e.g. AGGT-GA)
    distant_sequence: str
        A string of nucleotides in a sequence after the alignment
        with a reference (e.g. AGC-AGA)

    Returns
    -------
    float
        The Jukes-Cantor corrected genetic distance using Hamming distance.
        For example 1.163.

    """
    # count mismatches and valid positions, indels are ignored
    mismatches = 0
    valid_positions = 0
    
    for ref_base, dist_base in zip(reference_sequence, distant_sequence):
        # skip positions with gaps or indels and do not count
        if ref_base == '-' or dist_base == '-':
            continue
        
        valid_positions += 1
        if ref_base != dist_base:
            mismatches += 1
    
    if valid_positions == 0:
        return 0.0
    
    # calculate proportion of differing sites (p)
    p = mismatches / valid_positions
    
    # using jukes-cantor correction formula d = -3/4 * ln(1 - 4p/3)
    # avoid log of negative number or zero 
    if p >= 0.75:
        # when p is too large JC correction becomes undefined
        # make sure to return a large value and handle accordingly
        return float('inf')
    
    jc_distance = -0.75 * np.log(1 - (4 * p / 3))
    
    # return distance in same units as Hamming via number of substitutions
    return jc_distance * valid_positions

def kimura_two_parameter(reference_sequence: str, distant_sequence: str) -> float:
    """The Kimura Two Parameter correction for estimating genetic distances
    calculated with Hamming distance.
    Should return genetic distance with the same unit as if not corrected.

    Parameters
    ----------
    reference_sequence: str
        A string of nucleotides in a sequence used as a reference
        in an alignment with other (e.g. AGGT-GA)
    distant_sequence: str
        A string of nucleotides in a sequence after the alignment
        with a reference (e.g. AGC-AGA)

    Returns
    -------
    float
        The Kimura corrected genetic distance using Hamming distance.
        For example 1.196.

    """
    # define transitions and transversions
    transitions = {('A', 'G'), ('G', 'A'), ('C', 'T'), ('T', 'C')}
    
    transitions_count = 0
    transversions_count = 0
    valid_positions = 0
    
    for ref_base, dist_base in zip(reference_sequence, distant_sequence):
        # skip positions with gaps or indels and do not count
        if ref_base == '-' or dist_base == '-':
            continue
        
        valid_positions += 1
        if ref_base != dist_base:
            if (ref_base, dist_base) in transitions:
                transitions_count += 1
            else:
                transversions_count += 1
    
    if valid_positions == 0:
        return 0.0
    
    # calculate proportion of transitional differences (P)
    # and proportion of transversional differences (Q)
    P = transitions_count / valid_positions
    Q = transversions_count / valid_positions
    
    # using kimura two-parameter correction formula
    # d = -0.5 * ln((1 - 2P - Q) * sqrt(1 - 2Q))
    term1 = 1 - 2 * P - Q
    term2 = 1 - 2 * Q
    
    if term1 <= 0 or term2 <= 0:
        return float('inf')
    
    k2p_distance_per_site = -0.5 * np.log(term1 * np.sqrt(term2))
    
    # return distance in same unit as uncorrected (total substitutions)
    # multiply by valid positions to get total distance
    return k2p_distance_per_site * valid_positions