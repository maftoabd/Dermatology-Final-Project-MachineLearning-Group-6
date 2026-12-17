# MV-FS-Ensemble: A Multi-View Feature-Selected Ensemble for Erythemato-Squamous Disease Classification

Final project for the **Machine Learning** course, Department of Mathematics, Institut Teknologi Sepuluh Nopember (ITS).

📄 **Paper (Overleaf):** [link Overleaf di sini]
📊 **Slides:** [link PPT di sini]

**Authors**
- Femita Pamudyawati (5002231109)
- Abdullah Maftuch (5002231110)
- Prisfa Oktantino Wahyu Pratama (5002231136)

**Lecturer:** Mohammad Iqbal, S.Si., M.Si., Ph.D.

---

## Overview

Six erythemato-squamous diseases (psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, and pityriasis rubra pilaris) share erythema and scaling and are hard to tell apart, even from a biopsy. This project proposes **MV-FS-Ensemble**, which:

1. splits the 34 attributes into three **views**: clinical (12), histopathological (22), and combined (34);
2. keeps the top 75% of features in each view by **mutual information**, fitted inside every training fold;
3. trains **three diverse learners** (Logistic Regression, calibrated RBF-SVM, Random Forest) on each view, giving **9 base learners**;
4. combines their class probabilities by **soft voting**.

Because strong baselines already reach ~0.97 macro-F1 on this dataset, we put equal weight on **rigorous evaluation**: repeated stratified CV, leakage-free pipelines, a corrected significance test, an ablation study, and SHAP interpretation.

![Framework](outputs/framework.png)

---

## Dataset

- **Source:** [Kaggle: Dermatology Dataset (Classification)](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification), a copy of the UCI Dermatology dataset (Güvenir et al., 1998)
- **366 patients, 34 features, 6 classes**
- 12 clinical features (11 graded 0–3 or binary, plus age) and 22 histopathological features (graded 0–3)
- `age` has 8 missing values encoded as `?`

| Class | Patients |
|---|---|
| Psoriasis | 112 |
| Seborrheic dermatitis | 61 |
| Lichen planus | 72 |
| Pityriasis rosea | 49 |
| Chronic dermatitis | 52 |
| Pityriasis rubra pilaris | 20 |

---

## Method

```
            ┌─ Clinical view (12) ────────► MI select (9)  ► {LR, SVM, RF} ─┐
 Patient ───┼─ Histopathological view (22) ► MI select (17) ► {LR, SVM, RF} ─┼─► average 9 probability vectors ─► argmax
            └─ Combined view (34) ────────► MI select (26) ► {LR, SVM, RF} ─┘
```

- **Preprocessing (inside each fold):** median imputation of age → mutual information feature selection → standardization (LR and SVM only)
- **SVM probabilities:** Platt (sigmoid) calibration with internal 5-fold CV
- **Combiner:** unweighted soft voting (no trainable meta-learner)

## Evaluation protocol

- **Repeated stratified 5-fold CV × 10 repeats = 50 folds** (≈292 train / 74 test patients per fold). All models use the same splits.
- **Metrics:** macro-F1 (primary), accuracy, balanced accuracy, reported as mean ± std over 50 folds
- **Significance tests:** paired *t*-test, Wilcoxon signed-rank, and the **corrected resampled *t*-test (Nadeau & Bengio, 2003)**, with Holm correction at α = 0.05. The corrected test is treated as the primary criterion.

---

## Results

### Comparison with baselines

| Model | Macro-F1 | Accuracy | Balanced Acc. |
|---|---|---|---|
| **MV-FS-Ensemble (ours)** | **0.9808 ± 0.0138** | **0.9831 ± 0.0122** | **0.9806 ± 0.0140** |
| SVM (RBF) | 0.9712 ± 0.0211 | 0.9738 ± 0.0191 | 0.9717 ± 0.0205 |
| Random Forest | 0.9681 ± 0.0213 | 0.9727 ± 0.0179 | 0.9655 ± 0.0243 |
| MLP | 0.9666 ± 0.0246 | 0.9694 ± 0.0225 | 0.9672 ± 0.0239 |
| Logistic Regression | 0.9661 ± 0.0242 | 0.9694 ± 0.0218 | 0.9666 ± 0.0236 |
| XGBoost | 0.9611 ± 0.0280 | 0.9661 ± 0.0223 | 0.9608 ± 0.0291 |
| LightGBM | 0.9608 ± 0.0213 | 0.9653 ± 0.0197 | 0.9625 ± 0.0206 |
| KNN (k=5) | 0.9574 ± 0.0260 | 0.9596 ± 0.0242 | 0.9605 ± 0.0239 |
| Decision Tree | 0.9247 ± 0.0309 | 0.9396 ± 0.0209 | 0.9265 ± 0.0318 |
| Gaussian NB | 0.8336 ± 0.0398 | 0.8719 ± 0.0265 | 0.8642 ± 0.0318 |

> **Note on significance:** the standard paired *t*-test and Wilcoxon find MV-FS-Ensemble significantly better than all baselines, but both are optimistic because CV folds overlap. Under the **corrected test**, the improvement is significant only against Decision Tree and Gaussian NB. Our claim is therefore **comparable-or-better accuracy with lower fold-to-fold variance**, not a definite improvement.

### Ablation study

| Variant | Macro-F1 | Δ vs full |
|---|---|---|
| MV-FS-Ensemble (full) | 0.9808 ± 0.0138 | – |
| No feature selection | 0.9727 ± 0.0197 | −0.0081 |
| No multi-view (combined view only) | 0.9749 ± 0.0186 | −0.0060 |
| Neither (plain LR + SVM + RF) | 0.9729 ± 0.0206 | −0.0079 |
| Stacking instead of soft voting | 0.9774 ± 0.0169 | −0.0034 |
| Clinical view only | 0.8370 ± 0.0657 | −0.1438 |
| Histopathological view only | 0.9227 ± 0.0292 | −0.0581 |

### Key findings

- All remaining errors come from **seborrheic dermatitis ↔ pityriasis rosea**; the other four classes are classified perfectly across all repeats.
- **SHAP:** top features are koebner phenomenon, fibrosis of the papillary dermis, and clubbing of the rete ridges. Histopathological features contribute ~60% of total importance and clinical features ~40%.
- Clinical features alone are not enough (macro-F1 0.837), so **a biopsy is still needed** for a reliable diagnosis.

---

## How to run

```bash
git clone https://github.com/<username>/dermatology-mvfs-ensemble.git
cd dermatology-mvfs-ensemble
pip install -r requirements.txt
jupyter notebook notebooks/dermatology_mvfs_ensemble.ipynb
```

Run all cells from top to bottom. All figures and tables are saved to `outputs/`. If the CSV is missing, the notebook downloads the dataset automatically via `ucimlrepo`.

**Runtime:** around 20 minutes on a typical laptop (the stacking ablation alone takes about 11 minutes). All random seeds are fixed (`RANDOM_STATE = 42`).

## Repository structure

```
├── data/          dataset (CSV)
├── notebooks/     main notebook with all experiments
├── outputs/       figures and result tables used in the paper and slides
├── requirements.txt
└── README.md
```

---

## Limitations

- Gains over strong baselines are small and not significant under the corrected test (ceiling effect, n = 366).
- Single small dataset with no external validation.
- The 75% selection ratio and hyperparameters were fixed a priori, not tuned.
- The ablation without multi-view also reduces the ensemble from 9 to 3 learners.

## References

1. H. A. Güvenir, G. Demiröz, and N. İlter, "Learning differential diagnosis of erythemato-squamous diseases using voting feature intervals," *Artif. Intell. Med.*, vol. 13, no. 3, pp. 147–165, 1998.
2. J. Xie and C. Wang, "Using support vector machines with a novel hybrid feature selection method for diagnosis of erythemato-squamous diseases," *Expert Syst. Appl.*, vol. 38, no. 5, pp. 5809–5815, 2011.
3. A. K. Verma, S. Pal, and S. Kumar, "Classification of skin disease using ensemble data mining techniques," *Asian Pac. J. Cancer Prev.*, vol. 20, no. 6, pp. 1887–1894, 2019.
4. C. Nadeau and Y. Bengio, "Inference for the generalization error," *Mach. Learn.*, vol. 52, no. 3, pp. 239–281, 2003.
5. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. NeurIPS*, 2017.