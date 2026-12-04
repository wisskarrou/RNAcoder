import numpy as np

PDB_MAPPING = {
    "5S": {
        "ec": {"4v4q": ["BA", "DA"]},
        "tt": {"4v51": ["BB", "DB"]}
    },
    "16S": {
        "ec": {"4v4q": ["AA", "CA"]},
        "tt": {"1j5e": ["A"], "4v4i": ["y"]}
    },
    "23S": {
        "ec": {"4v4q": ["BB", "DB"]},
        "tt": {"4v51": ["BA", "DA"], "4v4i": ["w"]}
    }
}

ribosome_alignment_pdb_ids = ["4v4q", "4v51", "4v4i", "1j5e"]

# ── canonical 18 LW families (same order as visualize_latent_space.py) ────────
LW_FAMILIES = [
    "cWW", "tWW",
    "cWH", "tWH", "cHW", "tHW",
    "cWS", "tWS", "cSW", "tSW",
    "cHS", "tHS", "cSH", "tSH",
    "cHH", "tHH",
    "cSS", "tSS",
]
N_FAM = len(LW_FAMILIES)  # 18

# Labels as they appear in the original image (Rows and Columns)
labels_image = [
    "cHH", "tWH", "cWW", "tHS", "cWS", "cSS", 
    "cWH", "cHS", "tWS", "tSS", "tWW", "tHH"
]

# Values extracted from the heatmap
isodiscrepancy_data = np.array([
    [8.9, 12.0, 14.7, 14.0, 13.7, 12.7, 15.1, 14.7, 16.2, 16.6, 16.2, 14.0],
    [12.0, 2.6, 10.6, 9.7, 14.3, 15.6, 11.2, 15.2, 13.8, 15.4, 11.9, 11.4],
    [14.7, 10.6, 4.1, 8.2, 9.2, 13.1, 14.5, 16.0, 12.4, 11.3, 11.1, 15.5],
    [14.0, 9.7, 8.2, 2.1, 7.0, 12.7, 12.0, 12.1, 10.0, 11.9, 13.1, 15.8],
    [13.7, 14.3, 9.2, 7.0, 3.5, 7.4, 14.9, 12.3, 10.9, 10.8, 14.6, 17.7],
    [12.7, 15.6, 13.1, 12.7, 7.4, 1.3, 15.8, 12.9, 13.8, 12.0, 17.1, 19.0],
    [15.1, 11.2, 14.5, 12.0, 14.9, 15.8, 3.2, 8.8, 8.4, 11.5, 10.6, 10.8],
    [14.7, 15.2, 16.0, 12.1, 12.3, 12.9, 8.8, 2.4, 7.9, 11.2, 14.7, 14.9],
    [16.2, 13.8, 12.4, 10.0, 10.9, 13.8, 8.4, 7.9, 3.4, 6.4, 9.6, 13.4],
    [16.6, 15.4, 11.3, 11.9, 10.8, 12.0, 11.5, 11.2, 6.4, 2.2, 9.0, 14.4],
    [16.2, 11.9, 11.1, 13.1, 14.6, 17.1, 10.6, 14.7, 9.6, 9.0, 3.8, 9.0],
    [14.0, 11.4, 15.5, 15.8, 17.7, 19.0, 10.8, 14.9, 13.4, 14.4, 9.0, 4.0]
])
# Mapping for families not explicitly in the image but equivalent geometrically
mapping = {
    "cHW": "cWH", "tHW": "tWH",
    "cSW": "cWS", "tSW": "tWS",
    "cSH": "cHS", "tSH": "tHS"
}

# Create a lookup dictionary from the original matrix
lookup = {}
for i, row_label in enumerate(labels_image):
    for j, col_label in enumerate(labels_image):
        lookup[(row_label, col_label)] = isodiscrepancy_data[i, j]

def get_value(lab1, lab2):
    # Normalize labels using the mapping if they aren't in the image
    l1 = mapping.get(lab1, lab1)
    l2 = mapping.get(lab2, lab2)
    return lookup.get((l1, l2), np.nan)

# Build the new 18x18 matrix
idi_mat = np.zeros((18, 18))

for i, row_f in enumerate(LW_FAMILIES):
    for j, col_f in enumerate(LW_FAMILIES):
        idi_mat[i, j] = get_value(row_f, col_f)