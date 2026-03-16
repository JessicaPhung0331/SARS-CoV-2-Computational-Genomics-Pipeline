import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio import Entrez, SeqIO
from collections import Counter
from typing import Tuple
import sys

sys.path.append(".")

from helper_functions import (
    neighbor_joining,
    Node,
    plot_nj_tree,
    reroot_tree,
    sort_children_by_leaves,
)

Entrez.email = "jessica.phung1@student.unsw.edu.au"


# problem 2: plotting a phylogenetic Tree
print("\n" + "=" * 80)
print("Testing Phylogenetic Tree Plotting")
print("=" * 80)

# create a simple test tree for Problem 2
print("\ncreating a simple test tree...")


# probelm 3: phylogenetic analysis of coronavirus

print("\n" + "=" * 80)
print("Coronavirus Phylogenetic Analysis")
print("=" * 80)


# part a) calculate Hamming distances and build initial tree (4 points)


print("\n" + "-" * 80)
print("Part (a): Loading sequences and building initial tree")
print("-" * 80)

try:
    # read the aligned coronavirus sequences
    sequences = list(SeqIO.parse("data/clustal_MSA_coronavirus.fasta", "fasta"))
    n_seqs = len(sequences)
    print(f"Loaded {n_seqs} coronavirus sequences")

    # extract labels and sequences
    labels = [seq.id for seq in sequences]
    seq_strings = [str(seq.seq) for seq in sequences]

    # display some sequence info
    print("\nSequence examples:")
    for i in range(min(5, n_seqs)):
        name = labels[i].split("|")[0]
        print(f"  {i+1}. {name[:60]}")
    if n_seqs > 5:
        print(f"  ... and {n_seqs - 5} more sequences")

    # calculate Hamming distance matrix
    print("\nCalculating Hamming distances...")
    distances = np.zeros((n_seqs, n_seqs))

    for i in range(n_seqs):
        for j in range(i + 1, n_seqs):
            # count hamming distance via mismatches
            dist = sum(c1 != c2 for c1, c2 in zip(seq_strings[i], seq_strings[j]))
            distances[i, j] = dist
            distances[j, i] = dist

    print(f"  Distance matrix shape: {distances.shape}")
    print(f"  Min distance: {distances[distances > 0].min():.0f}")
    print(f"  Max distance: {distances.max():.0f}")
    print(f"  Mean distance: {distances[distances > 0].mean():.0f}")

    # build phylogenetic tree using neighbor-joining
    print("\nBuilding phylogenetic tree with neighbor-joining...")
    tree = neighbor_joining(distances, labels)
    print("  Tree constructed successfully!")

    # plot initial tree a)
    print("\nPlotting initial tree...")
    fig, ax = plt.subplots(figsize=(14, 12))
    plot_nj_tree(tree, ax=ax)
    ax.set_title(
        "Coronavirus Phylogenetic Tree (Part a - Initial)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("problem3_part_a.png", dpi=150, bbox_inches="tight")
    print("  Initial tree saved as 'problem3_part_a.png'")
    plt.show()
    plt.close()

except FileNotFoundError:
    print("ERROR: Could not find 'data/clustal_MSA_coronavirus.fasta'")
    print("Please ensure the data file exists in the correct location.")
    exit(1)


# part b) root tree with Breda virus as outgroup

print("\n" + "-" * 80)
print("Part (b): Rerooting tree with Breda virus as outgroup")
print("-" * 80)


def find_node_by_name(node, search_term):
    """Recursively find a node containing search_term in its name."""
    if node is None:
        return None
    if search_term.lower() in node.name.lower():
        return node

    left_result = find_node_by_name(node.left, search_term)
    if left_result:
        return left_result

    right_result = find_node_by_name(node.right, search_term)
    return right_result


# find Breda virus node
print("\nSearching for Breda virus in tree...")
breda_node = find_node_by_name(tree, "Breda")

if breda_node:
    print(f"  Found outgroup: {breda_node.name}")
    print("Rerooting tree...")
    tree = reroot_tree(tree, breda_node)
    print("  Tree rerooted successfully!")
else:
    print("Warning: Breda virus not found in tree")
    print("  Proceeding with original tree structure")

# part c) sort children by number of leaves
print("\n" + "-" * 80)
print("Part (c): Sorting children by leaf count")
print("-" * 80)

print("Sorting tree nodes...")
sort_children_by_leaves(tree)
print("  Children sorted successfully!")
print("  (Left child now has fewer leaves than right child at each node)")


# part (d): Fetch coronavirus groups and add colors
print("\n" + "-" * 80)
print("Part (d): Fetching coronavirus groups from NCBI")
print("-" * 80)


def get_coronavirus_group(sequence_id):
    """
    Fetch coronavirus group from NCBI taxonomy.
    Returns: 'Alphacoronavirus', 'Betacoronavirus', 'Gammacoronavirus',
            'Deltacoronavirus', or 'Unknown'
    """
    try:
        # extract accession number
        accession = sequence_id.split("|")[1] if "|" in sequence_id else sequence_id

        # fetch from NCBI
        handle = Entrez.efetch(
            db="nucleotide", id=accession, rettype="gb", retmode="xml"
        )
        records = Entrez.read(handle)
        handle.close()

        # extract taxonomy
        if records:
            taxonomy = records[0].get("GBSeq_taxonomy", "")

            # determine group
            if "Alphacoronavirus" in taxonomy:
                return "Alphacoronavirus"
            elif "Betacoronavirus" in taxonomy:
                return "Betacoronavirus"
            elif "Gammacoronavirus" in taxonomy:
                return "Gammacoronavirus"
            elif "Deltacoronavirus" in taxonomy:
                return "Deltacoronavirus"

    except Exception as e:
        print(f"    Error: {str(e)[:50]}")

    return "Unknown"


# define color scheme for coronavirus groups
group_colors = {
    "Alphacoronavirus": "#FF6B6B",
    "Betacoronavirus": "#4ECDC4",
    "Gammacoronavirus": "#FFD93D",
    "Deltacoronavirus": "#95E1D3",
    "Unknown": "#A8A8A8",
}

print("\nFetching coronavirus groups from NCBI...")
print()

sequence_groups = {}
leaf_colors = {}

for i, label in enumerate(labels, 1):
    # show progress
    name_short = label.split("|")[0][:40]
    print(f"  [{i:2d}/{n_seqs}] {name_short:40s} ", end="", flush=True)

    # fetch group
    group = get_coronavirus_group(label)
    sequence_groups[label] = group
    leaf_colors[label] = group_colors[group]

    print(f"→ {group}")

# display group distribution
print("\n" + "=" * 80)
print("Coronavirus Group Distribution:")
print("=" * 80)
group_counts = Counter(sequence_groups.values())
for group in sorted(group_counts.keys()):
    count = group_counts[group]
    bar = "█" * (count * 2)
    print(f"  {group:20s}: {count:2d} sequences {bar}")

# plot final tree with all improvements
print("\n" + "=" * 80)
print("Creating final phylogenetic tree visualization")
print("=" * 80)

fig, ax = plt.subplots(figsize=(16, 14))

# plot tree with color-coded leaves
plot_nj_tree(tree, ax=ax, colors=leaf_colors)

# set title
ax.set_title(
    "Phylogenetic Tree of Coronaviruses\n"
    + "(Rerooted with Breda virus, colored by coronavirus group)",
    fontsize=14,
    fontweight="bold",
    pad=20,
)

# legend
from matplotlib.patches import Patch

legend_elements = []
for group in [
    "Alphacoronavirus",
    "Betacoronavirus",
    "Gammacoronavirus",
    "Deltacoronavirus",
    "Unknown",
]:
    if group in sequence_groups.values():
        legend_elements.append(
            Patch(
                facecolor=group_colors[group],
                edgecolor="black",
                label=f"{group} ({group_counts[group]})",
            )
        )

ax.legend(
    handles=legend_elements,
    loc="upper left",
    fontsize=11,
    title="Coronavirus Groups",
    title_fontsize=12,
    framealpha=0.95,
)

plt.tight_layout()

# save in both formats
plt.savefig("problem3.svg", format="svg", bbox_inches="tight", dpi=300)
plt.savefig("problem3.png", dpi=150, bbox_inches="tight")

print("\nFinal tree saved as:")
print("    - problem3.svg (main deliverable)")
print("    - problem3.png (for viewing)")

plt.show()
plt.close()


# Recombination

print("\n" + "=" * 80)
print("Recombination Analysis")
print("=" * 80)

# 1. fetch spike protein sequences for Human-SARS-CoV-2, Bat-CoV RaTG13, and Pangolin-CoV
# 2. perform global alignment (human-to-bat and human-to-pangolin)
# 3. use sliding window approach to calculate similarity
# 4. plot similarity sequences
# 5. save as recombination.svg


# accession codes for the three viruses
accession_codes = {
    "Human-SARS-CoV-2": "NC_045512",
    "Bat-CoV RaTG13": "MN996532",
    "Pangolin-CoV MP789": "MT121216",
}

# fetch spike protein sequences
print("\nFetching spike protein sequences from NCBI...")
print("-" * 80)


def fetch_spike_protein(accession: str) -> str:
    try:
        # fetch the GenBank record
        handle = Entrez.efetch(
            db="nucleotide", id=accession, rettype="gb", retmode="text"
        )
        record = SeqIO.read(handle, "genbank")
        handle.close()

        # find the spike protein (S protein) in the features
        for feature in record.features:
            if feature.type == "CDS":
                # Check if this is the spike protein
                qualifiers = feature.qualifiers
                if "product" in qualifiers:
                    product = " ".join(qualifiers["product"]).lower()
                    if (
                        "spike" in product
                        or "surface glycoprotein" in product
                        or "s protein" in product
                    ):
                        # Extract the amino acid sequence
                        if "translation" in qualifiers:
                            return qualifiers["translation"][0]

        print(f"  Spike protein not found in CDS features for {accession}")

    except Exception as e:
        print(f"  Error fetching {accession}: {e}")

    return None


# fetch sequences
spike_sequences = {}
for name, accession in accession_codes.items():
    print(f"\nFetching {name} ({accession})...")
    seq = fetch_spike_protein(accession)
    if seq:
        spike_sequences[name] = seq
        print(f"  Success! Length: {len(seq)} amino acids")
    else:
        print(f"  Failed to fetch {name}")

# check for all sequences
if len(spike_sequences) == 3:
    print(f"\nAll spike protein sequences fetched successfully!")
else:
    print(f"\nWarning: Only fetched {len(spike_sequences)}/3 sequences")
    print("  The analysis will continue with available sequences.")

# global alignment


def global_alignment(seq1, seq2, scoring_function):
    m, n = len(seq1), len(seq2)

    # initialise scoring matrix
    score_matrix = np.zeros((m + 1, n + 1))
    gap_penalty = -11

    # initialise first column and row with gap penalties
    for i in range(1, m + 1):
        score_matrix[i][0] = i * gap_penalty

    for j in range(1, n + 1):
        score_matrix[0][j] = j * gap_penalty

    # fill scoring matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            match = score_matrix[i - 1][j - 1] + scoring_function(
                seq1[i - 1], seq2[j - 1]
            )
            delete = score_matrix[i - 1][j] + gap_penalty
            insert = score_matrix[i][j - 1] + gap_penalty
            score_matrix[i][j] = max(match, delete, insert)

    # traceback
    align1, align2 = "", ""
    i, j = m, n

    while i > 0 or j > 0:
        # if both sequences have characters remaining
        if i > 0 and j > 0:
            current_score = score_matrix[i][j]
            diagonal_score = score_matrix[i - 1][j - 1] + scoring_function(
                seq1[i - 1], seq2[j - 1]
            )
            up_score = score_matrix[i - 1][j] + gap_penalty
            left_score = score_matrix[i][j - 1] + gap_penalty

            # check direction used
            if abs(current_score - diagonal_score) < 1e-10:  # float comparison
                align1 = seq1[i - 1] + align1
                align2 = seq2[j - 1] + align2
                i -= 1
                j -= 1
            elif abs(current_score - up_score) < 1e-10:
                align1 = seq1[i - 1] + align1
                align2 = "-" + align2
                i -= 1
            else:  # must be from left
                align1 = "-" + align1
                align2 = seq2[j - 1] + align2
                j -= 1

        # only seq1 has characters remaining (i > 0, j == 0)
        elif i > 0:
            align1 = seq1[i - 1] + align1
            align2 = "-" + align2
            i -= 1

        # only seq2 has characters remaining (i == 0, j > 0)
        else:
            align1 = "-" + align1
            align2 = seq2[j - 1] + align2
            j -= 1

    final_score = float(score_matrix[m][n])
    return align1, align2, final_score


# define simple scoring function
def simple_scoring(a, b):
    """simple scoring function: +1 for match, -1 for mismatch"""
    return 1 if a == b else -1


print("\n" + "=" * 80)
print("Performing global alignments")
print("-" * 80)

# align Human SARS-CoV-2 to Bat and Pangolin
if len(spike_sequences) == 3:
    human_seq = spike_sequences["Human-SARS-CoV-2"]
    bat_seq = spike_sequences["Bat-CoV RaTG13"]
    pangolin_seq = spike_sequences["Pangolin-CoV MP789"]

    print(f"\nSequence lengths:")
    print(f"  Human SARS-CoV-2: {len(human_seq)} aa")
    print(f"  Bat RaTG13: {len(bat_seq)} aa")
    print(f"  Pangolin MP789: {len(pangolin_seq)} aa")

    print("\nAligning Human SARS-CoV-2 to Bat RaTG13...")
    human_bat_align1, human_bat_align2, score1 = global_alignment(
        human_seq, bat_seq, simple_scoring
    )
    print(f"   Alignment complete!")
    print(f"    Score: {score1}")
    print(f"    Alignment length: {len(human_bat_align1)} positions")

    print("\nAligning Human SARS-CoV-2 to Pangolin MP789...")
    human_pangolin_align1, human_pangolin_align2, score2 = global_alignment(
        human_seq, pangolin_seq, simple_scoring
    )
    print(f"  Alignment complete!")
    print(f"    Score: {score2}")
    print(f"    Alignment length: {len(human_pangolin_align1)} positions")
else:
    print("\nError: Not all sequences fetched. Cannot proceed with alignment.")
    print("  Using dummy data for testing")
    length = 1200
    human_bat_align1 = "A" * length
    human_bat_align2 = "A" * length
    human_pangolin_align1 = "A" * length
    human_pangolin_align2 = "A" * length


# find RBD region


print("\n" + "=" * 80)
print("Identifying Receptor Binding Domain (RBD)")
print("-" * 80)

# RBD in SARS-CoV-2 spike protein is at positions 319-541 (amino acids)
RBD_START = 319
RBD_END = 541


def find_alignment_positions(aligned_seq: str, start: int, end: int) -> Tuple[int, int]:
    """
    Find the alignment positions corresponding to sequence positions.
    Accounts for gaps in the alignment.
    """
    seq_pos = 0
    align_start = None
    align_end = None

    for align_pos, char in enumerate(aligned_seq):
        if char != "-":
            seq_pos += 1
            if seq_pos == start and align_start is None:
                align_start = align_pos
            if seq_pos == end:
                align_end = align_pos
                break

    return align_start, align_end


# find RBD in both alignments
rbd_bat_start, rbd_bat_end = find_alignment_positions(
    human_bat_align1, RBD_START, RBD_END
)
rbd_pang_start, rbd_pang_end = find_alignment_positions(
    human_pangolin_align1, RBD_START, RBD_END
)

print(f"\nRBD coordinates in Human sequence: {RBD_START}-{RBD_END} (223 aa)")
print(f"\nRBD in Human-Bat alignment:")
print(f"  Alignment positions: {rbd_bat_start}-{rbd_bat_end}")
print(f"\nRBD in Human-Pangolin alignment:")
print(f"  Alignment positions: {rbd_pang_start}-{rbd_pang_end}")

# sliding window similarity analysis


print("\n" + "=" * 80)
print("Step 4: Sliding window similarity analysis")
print("-" * 80)


def sliding_window_similarity(
    align1: str, align2: str, window_size: int = 100
) -> np.ndarray:
    length = len(align1)
    similarities = []

    for i in range(length - window_size + 1):
        window1 = align1[i : i + window_size]
        window2 = align2[i : i + window_size]

        # count matches, exclude gaps
        matches = sum(
            1 for a, b in zip(window1, window2) if a == b and a != "-" and b != "-"
        )
        non_gaps = sum(1 for a, b in zip(window1, window2) if a != "-" and b != "-")

        if non_gaps > 0:
            similarity = (matches / non_gaps) * 100  # percentage for analysis
        else:
            similarity = 0

        similarities.append(similarity)

    return np.array(similarities)


window_size = 100
print(f"\nWindow size: {window_size} amino acids")

print("\nCalculating similarity for Human-Bat alignment...")
bat_similarity = sliding_window_similarity(
    human_bat_align1, human_bat_align2, window_size
)
print(f"  Generated {len(bat_similarity)} similarity values")

print("\nCalculating similarity for Human-Pangolin alignment...")
pangolin_similarity = sliding_window_similarity(
    human_pangolin_align1, human_pangolin_align2, window_size
)
print(f"  Generated {len(pangolin_similarity)} similarity values")

# create visualization

print("\n" + "=" * 80)
print("Step 5: Creating visualization")
print("-" * 80)

# create two subplots since alignments have different lengths
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=False)

# plot 1: human-bat similarity
positions_bat = np.arange(len(bat_similarity))
ax1.plot(
    positions_bat,
    bat_similarity,
    color="#2E86AB",
    linewidth=2.5,
    alpha=0.9,
    label="Bat RaTG13",
)
ax1.fill_between(positions_bat, bat_similarity, alpha=0.3, color="#2E86AB")

# highlight RBD in bat alignment
if rbd_bat_start is not None and rbd_bat_end is not None:
    rbd_window_start_bat = max(0, rbd_bat_start - window_size // 2)
    rbd_window_end_bat = min(len(bat_similarity), rbd_bat_end - window_size // 2)
    ax1.axvspan(
        rbd_window_start_bat, rbd_window_end_bat, alpha=0.25, color="gold", zorder=0
    )
    ax1.axvline(
        rbd_window_start_bat, color="darkorange", linestyle="--", linewidth=2, alpha=0.8
    )
    ax1.axvline(
        rbd_window_end_bat, color="darkorange", linestyle="--", linewidth=2, alpha=0.8
    )
    mid_rbd_bat = (rbd_window_start_bat + rbd_window_end_bat) / 2
    ax1.annotate(
        "RBD",
        xy=(mid_rbd_bat, 97),
        fontsize=11,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.7),
    )

ax1.set_ylabel("Similarity (%)", fontsize=11, fontweight="bold")
ax1.set_title("Human SARS-CoV-2 vs Bat RaTG13", fontsize=12, fontweight="bold")
ax1.legend(loc="lower right", fontsize=10)
ax1.grid(True, alpha=0.3, linestyle="--")
ax1.set_ylim([70, 105])

# plot 2: human-pangolin similarity
positions_pang = np.arange(len(pangolin_similarity))
ax2.plot(
    positions_pang,
    pangolin_similarity,
    color="#A23B72",
    linewidth=2.5,
    alpha=0.9,
    label="Pangolin MP789",
)
ax2.fill_between(positions_pang, pangolin_similarity, alpha=0.3, color="#A23B72")

# highlight RBD in pangolin alignment
if rbd_pang_start is not None and rbd_pang_end is not None:
    rbd_window_start_pang = max(0, rbd_pang_start - window_size // 2)
    rbd_window_end_pang = min(len(pangolin_similarity), rbd_pang_end - window_size // 2)
    ax2.axvspan(
        rbd_window_start_pang, rbd_window_end_pang, alpha=0.25, color="gold", zorder=0
    )
    ax2.axvline(
        rbd_window_start_pang,
        color="darkorange",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
    )
    ax2.axvline(
        rbd_window_end_pang, color="darkorange", linestyle="--", linewidth=2, alpha=0.8
    )
    mid_rbd_pang = (rbd_window_start_pang + rbd_window_end_pang) / 2
    ax2.annotate(
        "RBD",
        xy=(mid_rbd_pang, 97),
        fontsize=11,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.7),
    )

ax2.set_xlabel("Position in Alignment", fontsize=11, fontweight="bold")
ax2.set_ylabel("Similarity (%)", fontsize=11, fontweight="bold")
ax2.set_title("Human SARS-CoV-2 vs Pangolin MP789", fontsize=12, fontweight="bold")
ax2.legend(loc="lower right", fontsize=10)
ax2.grid(True, alpha=0.3, linestyle="--")
ax2.set_ylim([70, 105])

# title for problem 4
fig.suptitle(
    "Sliding Window Similarity Analysis of SARS-CoV-2 Spike Protein\nEvidence for Recombination",
    fontsize=14,
    fontweight="bold",
    y=0.995,
)

plt.tight_layout()
plt.savefig("recombination.svg", format="svg", bbox_inches="tight", dpi=300)
plt.savefig("recombination.png", dpi=300, bbox_inches="tight")
print("\n✓ Visualization saved as 'recombination.svg' and 'recombination.png'")
plt.show()
plt.close()


# analyze similarities inside and outside RBD
print("\n" + "=" * 80)
print("Analyzing similarity in RBD vs non-RBD regions")
print("-" * 80)

# for bat alignment
if rbd_bat_start is not None and rbd_bat_end is not None:
    rbd_window_start_bat = max(0, rbd_bat_start - window_size // 2)
    rbd_window_end_bat = min(len(bat_similarity), rbd_bat_end - window_size // 2)

    bat_rbd_sim = np.mean(bat_similarity[rbd_window_start_bat:rbd_window_end_bat])
    outside_bat_indices = list(range(0, rbd_window_start_bat)) + list(
        range(rbd_window_end_bat, len(bat_similarity))
    )
    bat_outside_sim = (
        np.mean(bat_similarity[outside_bat_indices]) if outside_bat_indices else 0
    )

    print(f"\nBat RaTG13 similarity:")
    print(f"  Inside RBD:  {bat_rbd_sim:.2f}%")
    print(f"  Outside RBD: {bat_outside_sim:.2f}%")
    print(f"  Difference:  {bat_rbd_sim - bat_outside_sim:+.2f}%")

# for pangolin alignment
if rbd_pang_start is not None and rbd_pang_end is not None:
    rbd_window_start_pang = max(0, rbd_pang_start - window_size // 2)
    rbd_window_end_pang = min(len(pangolin_similarity), rbd_pang_end - window_size // 2)

    pang_rbd_sim = np.mean(
        pangolin_similarity[rbd_window_start_pang:rbd_window_end_pang]
    )
    outside_pang_indices = list(range(0, rbd_window_start_pang)) + list(
        range(rbd_window_end_pang, len(pangolin_similarity))
    )
    pang_outside_sim = (
        np.mean(pangolin_similarity[outside_pang_indices])
        if outside_pang_indices
        else 0
    )

    print(f"\nPangolin MP789 similarity:")
    print(f"  Inside RBD:  {pang_rbd_sim:.2f}%")
    print(f"  Outside RBD: {pang_outside_sim:.2f}%")
    print(f"  Difference:  {pang_rbd_sim - pang_outside_sim:+.2f}%")

print(f"\n{'='*80}")
print("Results:")
print(f"{'='*80}")
if "bat_rbd_sim" in locals() and "pang_rbd_sim" in locals():
    if pang_rbd_sim > bat_rbd_sim:
        print("Inside RBD: Pangolin is MORE similar to SARS-CoV-2")
        print(f"  (Pangolin: {pang_rbd_sim:.1f}% vs Bat: {bat_rbd_sim:.1f}%)")
    else:
        print("Inside RBD: Bat is MORE similar to SARS-CoV-2")
        print(f"  (Bat: {bat_rbd_sim:.1f}% vs Pangolin: {pang_rbd_sim:.1f}%)")

    if bat_outside_sim > pang_outside_sim:
        print("Outside RBD: Bat is MORE similar to SARS-CoV-2")
        print(f"  (Bat: {bat_outside_sim:.1f}% vs Pangolin: {pang_outside_sim:.1f}%)")
    else:
        print("✓Outside RBD: Pangolin is MORE similar to SARS-CoV-2")
        print(f"  (Pangolin: {pang_outside_sim:.1f}% vs Bat: {bat_outside_sim:.1f}%)")
