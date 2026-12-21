# Machine Learning and Data Mining II

Four labworks covering exploratory data analysis, dimensionality reduction, clustering, and supervised classification. Each combines executable notebooks, visual diagnostics, and a LaTeX report with a compiled PDF.

**Stack:** Python · Jupyter · NumPy · pandas · SciPy · scikit-learn · Matplotlib · seaborn · LaTeX. Selected notebooks also use Hugging Face `datasets` and `openpyxl` for data loading.

## Repository structure

```text
labwork1/
├── hoang_spotify/
├── nhat_stroke/
└── report_latex/        # LaTeX source and final PDF
labwork2/
├── hoang_spotify/
├── nhat_drybean/
├── subspace_basehock/
└── report_latex/        # LaTeX source and final PDF
labwork3/
├── hoang_diabetes/
├── nhat_imaseg/
└── report/              # LaTeX source and final PDF
labwork4/
├── hoang_diabetes/
├── nhat_steel/
└── report/              # LaTeX source and final PDF
```

Dataset folders hold notebooks and local data. Each labwork also includes its assignment PDF.

## Labworks at a glance

| Lab | Topic / methods | Datasets | Verified results / highlights | Report / notebooks |
| --- | --- | --- | --- | --- |
| 1 | Cleaning, encoding, standardization, covariance/correlation, PCA | Stroke Prediction; Spotify Tracks | Stroke: **10 PCs retain 82.21% variance**. Spotify: **6 PCs retain 82.77%**. | [PDF](labwork1/report_latex/ML2%20Labwork%201%20report.pdf) · [Stroke notebook](labwork1/nhat_stroke/stroke_pca.ipynb) · [Spotify notebook](labwork1/hoang_spotify/spotify_data_analysis.ipynb) |
| 2 | K-means / K-means++, TF-IDF, TruncatedSVD, random feature subspaces | Spotify Tracks; Dry Bean; BASEHOCK text data | Dry Bean: selected **K=8**, NMI **0.7310**. BASEHOCK: selected SVD-200 NMI **0.8251**, versus **0.7889** in original TF-IDF space. | [PDF](labwork2/report_latex/ML2_Labwork_2_report.pdf) · [Spotify notebook](labwork2/hoang_spotify/spotify_data_analysis.ipynb) · [Dry Bean notebook](labwork2/nhat_drybean/dry_bean_kmeans.ipynb) · [BASEHOCK notebook](labwork2/subspace_basehock/basehock_subspace.ipynb) |
| 3 | KNN, linear/polynomial/RBF SVM, scaling, PCA/SVD, stratified CV, LOOCV, OvO/OvR | UCI Image Segmentation; Diabetes 130-US Hospitals | Image Segmentation: tuned RBF SVM **97.13% test accuracy**, versus **95.69%** for CV-selected KNN. | [PDF](labwork3/report/ML2_Labwork_3_report.pdf) · [Image notebook](labwork3/nhat_imaseg/classification_imaseg.ipynb) · [Diabetes notebook](labwork3/hoang_diabetes/labwork3-report.ipynb) |
| 4 | Entropy/Gini Decision Trees, depth diagnostics, 100-tree Random Forests, bootstrap/OOB evaluation | Diabetes 130-US Hospitals; Steel Plates Faults | Steel: RF improves test accuracy from **74.04% to 80.72%**, with **78.22% OOB accuracy**. | [PDF](labwork4/report/ML2_Labwork_4_report.pdf) · [Diabetes notebook](labwork4/hoang_diabetes/labwork4_diabetes.ipynb) · [Steel notebook](labwork4/nhat_steel/classification_steel.ipynb) |

## Highlights

### Labwork 1 — Understanding and compressing tabular data

- Clean, encode, standardize, and analyze tabular data before PCA.
- Stroke preprocessing produces **5,109 observations × 17 encoded features**; Spotify cleaning retains **85,905 tracks**, with ten numerical features used for PCA.
- Compare variance thresholds, projections, and eigenvector weights; retained variance is not predictive accuracy.

### Labwork 2 — Evaluating clustering beyond a single score

- Profile Spotify tracks using nine standardized acoustic descriptors and a **seven-cluster** segmentation; compare centroid initialization and cluster-count choices.
- Deduplicate Dry Bean to **13,543 observations × 16 features** and compare internal separation with agreement against reference varieties.
- Compare TF-IDF, SVD, and random subspaces on **1,993 BASEHOCK documents × 4,862 features**. Dry Bean cluster-count and BASEHOCK rank selection use reference labels; NMI measures descriptive agreement, not held-out accuracy.

### Labwork 3 — Selecting and comparing classifiers

- Compare feature scaling, neighborhood size, kernel choice, and dimensionality reduction using stratified splits and cross-validation.
- Evaluate the selected Image Segmentation classifiers on the same **418-observation test set**, with confusion matrices, F1 scores, and ROC analysis.
- Study imbalanced hospital readmission prediction using patient-level filtering and a **10,000-patient sample**. Compare accuracy with minority-class performance and document preprocessing limits.

### Labwork 4 — Generalization, interpretability, and ensemble cost

- Compare a single tree with **100-tree forests** using the same preprocessing and stratified train/test split within each dataset.
- On Steel's **389-observation test set**, RF adds **26 correct predictions** and raises macro-F1 from **0.7390 to 0.8029**.
- On the full cleaned Diabetes dataset (**69,970 patients**), entropy RF improves accuracy from **49.32% to 60.54%**, but macro-F1 falls from **0.3687 to 0.3406**. Analyze minority recall, OOB estimates, interpretability, and cost.

## Reproducibility

```sh
python -m venv .venv
# Activate: source .venv/bin/activate (macOS/Linux) or .\.venv\Scripts\Activate.ps1 (PowerShell)
python -m pip install jupyterlab numpy pandas scipy scikit-learn matplotlib seaborn datasets openpyxl threadpoolctl ipywidgets
python -m jupyterlab
```

Run notebooks from their dataset folders and check the data-loading cell before execution; results above are from saved outputs.

From a report folder with its referenced assets available, build with a LaTeX distribution: `pdflatex main.tex && pdflatex main.tex`.
