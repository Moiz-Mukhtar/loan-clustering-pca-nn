# Loan Applicants: K-means Clusters, PCA and a Neural Network

**Author:** Moiz Mukhtar

## Dataset
- **Name:** Loan Prediction Problem Dataset (training file, 614 rows × 13 columns)
- **Source:** Kaggle – https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset
- **File in this repo:** `loan_data.csv`
- **Target:** `Loan_Status` (Y = approved, N = rejected). It is kept aside for K-means and PCA and only used to check the clusters and to train the neural network.

## Summary
1. K-means on the scaled data found 5 groups of applicants. One of them, "Bad credit history", has a 93% rejection rate (the overall rate is 31%), even though K-means never saw the target.
2. Scaling changes everything. Without it, K-means and the neural network only "see" income, and the unscaled network finds just 1 of 38 rejected loans.
3. PCA could not shrink this data much: 11 of 12 components are needed to keep 95% of the information. PC1 means "bigger family, bigger loan" and PC2 means "urban vs semi-urban".

## Chosen K and best model
- **Chosen K = 5**: highest silhouette score among small K (0.173), and every cluster has a clear meaning.
- **Best model: MLP with one hidden layer of 8 neurons (scaled data)**, train 0.845 and test 0.797. It has the best test score and the smallest train–test gap; bigger networks overfit.

| Model | Train score | Test score |
|---|---|---|
| Random Forest + ratio features (earlier best model) | 1.000 | 0.772 |
| MLP (16, 8), scaled | 0.947 | 0.691 |
| MLP (16, 8), unscaled | 0.692 | 0.699 |
| **MLP (8,), scaled** | **0.845** | **0.797** |
| MLP (32, 16), scaled | 0.974 | 0.740 |

## How to run
```bash
git clone https://github.com/Moiz-Mukhtar/loan-clustering-pca-nn.git
cd loan-clustering-pca-nn
pip install -r requirements.txt
jupyter notebook loan_clustering_pca_nn.ipynb
```
Then choose **Kernel → Restart & Run All**. The charts are saved in the `figures/` folder.

## Files
- `loan_clustering_pca_nn.ipynb` – the notebook (Steps 1–8)
- `loan_data.csv` – dataset
- `requirements.txt` – Python packages
- `figures/` – charts used in the report
