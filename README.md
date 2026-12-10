
# JMIA

  
## Repository Description 
This repository provides code and benchmark materials for the research: **RASRAG: A Domain-Specific RAG Framework and Benchmark for Robotic-Assisted Surgery**. Benchmark questions and reference answers, stored model outputs, anonymized surgeon ratings, implementation and evaluation code, and revision-analysis materials are publicly available in this repository. The tagged revision snapshot **v1.5-JMAI** includes the Q022 clarification, Q127 correction, revised scores and analysis scripts, the confirmed GPT-4o snapshot, and G1’s check of the Table S4 classifications. The release also includes the corrected 300-configuration threshold evaluation and replacement Figure 8. Full textbook corpora are not redistributed. The reported agreement is **RASRAG α = 0.793**, reproduced by the [historical agreement analysis](revision/agreement/README.md). See [revision materials and reproducibility status](revision/README.md).

**Repository status.** The code behind this study was developed across several versions, which we are now consolidating into this repository. We have updated the repository as far as possible, but some results may still be missing and some files may not yet be fully consistent with each other or with the paper. Please bear with us while this work continues, and open an issue if you find a discrepancy.

You may find the following documents:

- **JMIA.xlsx**: This file contains the RAS QA benchmark, a subset of our RASRAG for the first textbook (*ras_texbook_sample*), alongside the corresponding benchmark QAs from the textbook (*RAS QA Sample*). It also includes the full table with answers for each model and RAG (from Tables 1 & 2), as well as the surgeon evaluation described in Section 3.3. For this evaluation, four QA sets (Ground Truth, GPT-4o, GPT-5, and RASRAG+Mistral-7B) were shuffled and reviewed by expert raters. For full transparency, we have included the shuffled and blinded QAs provided to the experts, the mapping of the shuffled QAs, and the grades reported in Figure 4 of the paper.

![plot](./hist_grades.png)

  **Correction, item Q127 (sheet *QA_for_surgeons*, row 129).** When the surgeon set was assembled (May 2025), the question text of Q127 was overwritten with the question of Q123 ("Which arteries supply the lateral hemi-circumference of the nipple–areola complex?"); its reference answer was not changed. The original question is restored in this release: "How is the tumescent injection used during anterior mammary gland tunneling, and what role does electrocautery play in this step?" All generated answers, the blinded sheet (*QA_for_surgeons_blind*), the *mapping* and *Grades* sheets, and the reported results were obtained with the duplicated text, so for Q127 the systems answered Q123's question and were graded against the tumescent-injection reference. Q123 and Q127 are excluded from the RAGAS metrics (Table 1) and from three Table 2 rows; see Table S4 of the paper.

  **Clarification, item Q022 (sheet *BenchMark*, row 23).** The column *Clarified question (post-evaluation)* adds: "During gastrocolic ligament division in a sleeve gastrectomy, how far from the pylorus does the dissection extend, marking where the staple line will later start?" The original question remains in the *Question* column. All responses, grades and reported analyses use the original wording; this clarification was added after evaluation.

- **ras_qa_rag_eval.xlsx**: This file contains the evaluation results for all models discussed in Table 1. The *retrieved contents* from RASRAG have been removed, as they could be used to reconstruct the full dataset. These tables were generated using the RAGAS framework (see Section 3.1 for more details).

![plot](./tab1.png)

- **ras_qa_sample**, **ras_texbook_sample**: Also included in *JMIA.xlsx*, these are subsets of our dataset (specifically covering 3 procedures) made available to support the validity of our work. The textbook passages (here and in the `eval/` samples) are shortened to their opening words, marked […], to show the structure of the data without redistributing the copyrighted text.

- **tree_creation_book.py**, **RASRAG.py**: The RASRAG code described in Section 1. These scripts were used to generate the evaluation inputs for the RASRAG results in Tables 1 & 2 of the manuscript.

- **trad_cos_sim.py, embedding.py**: The equivalent script for the "classic" RAG used in Table 1 (Cosine Similarity).  


## Measurement Details
In this section, we provide additional insights into the details of our measurements: 


**Table 1**: The "Var" row was created using the `=STDEV(column above)` function in Excel (Gamma3). For **Context Precision**, the reported variance reflects the variability of the metric itself, as it is model-agnostic (cf. Eq. 7, Subsection 4.1). However, for **Context Recall**, the same conclusion cannot be drawn (cf. Eq. 9, Subsection 4.1).

 </pre>

## Clone Repository

```
git clone https://github.com/Borgioli/JMIA_2026.git
cd JMIA_2026
```


## Code Sections

Please check each directory:

- [RAG](RAG/): Codes to run the conventional RAG and our RASRAG through the surgeon Query-Answer (QA).
- [RAG Evaluation](eval/): Codes to evaluate the answers generated from each model using either the conventional RAG or our RASRAG.

