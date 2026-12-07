"""The 30-procedure taxonomy used in Table S1 and all procedure bootstraps."""
LUNG_CHAPTERS = (
    "Lung Lobectomies: General Principles and the Total Port, Transfissure Approach (Fissure First)",
    "Lung Upper Lobectomies",
    "Lung Lower Lobectomies",
)
LUNG_PROCEDURE = "Lung Lobectomy (Chapters 17, 18A and 18B)"


def group_procedures(labels):
    """Merge the three lung chapter labels; preserve every other label and row."""
    return labels.replace({chapter: LUNG_PROCEDURE for chapter in LUNG_CHAPTERS})
