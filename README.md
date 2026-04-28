# Data_Mining
# Text Data Tasks – NLP and Machine Learning Analysis

## Overview
This project explores Natural Language Processing (NLP) and Machine Learning techniques using a jokes dataset. The notebook demonstrates how different text embedding methods perform in visualization, classification, and clustering tasks.

The main goals are:
- Generate text embeddings using TF-IDF and SBERT
- Reduce dimensionality with PCA, t-SNE, and UMAP
- Visualize text representations
- Train classifiers on embeddings
- Perform unsupervised clustering analysis

---

## Dataset
The dataset contains **300 jokes** divided into **3 categories**.

### Columns
- `Joke` – text of the joke
- `ClassLabel` – category label

---

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- SentenceTransformers
- XGBoost
- UMAP
- Matplotlib

---

## Project Structure

```text
.
├── data/
│   └── jokes_dataset.csv
├── notebook.ipynb
├── README.md
└── requirements.txt
```

---

## Embedding Methods

### TF-IDF
Classical sparse text representation using term frequency statistics.

### SBERT
Deep semantic embeddings generated using:

```python
SentenceTransformer('all-mpnet-base-v2')
```

---

## Dimensionality Reduction

The embeddings are reduced using:
- PCA
- t-SNE
- UMAP

The reduced representations are visualized in 2D scatter plots with colors corresponding to joke categories.

---

## Classification

Two classifiers are evaluated:
- K-Nearest Neighbors (KNN)
- XGBoost

Both models are trained on:
- Full embeddings
- PCA-reduced embeddings

### Results Summary

| Embedding | Model | Accuracy | F1-score |
|------------|-------|-----------|-----------|
| TF-IDF | KNN | 0.9000 | 0.8556 |
| TF-IDF | XGBoost | 1.0000 | 1.0000 |
| SBERT | KNN | 0.9833 | 0.9785 |
| SBERT | XGBoost | 1.0000 | 1.0000 |

### Observations
- SBERT embeddings provide stronger semantic understanding than TF-IDF.
- XGBoost achieved perfect classification performance on this dataset.
- PCA reduction had little impact on SBERT performance.

---

## Clustering

The following clustering algorithms were tested:
- K-Means
- DBSCAN

Cluster quality was evaluated using:
- Adjusted Rand Index (ARI)

### Clustering Results

| Embedding | Method | KMeans ARI | DBSCAN ARI |
|------------|--------|-------------|-------------|
| TF-IDF | t-SNE | 0.059 | 0.000 |
| TF-IDF | UMAP | 0.059 | 0.000 |
| SBERT | t-SNE | 0.085 | -0.010 |
| SBERT | UMAP | 0.085 | -0.010 |

### Observations
- SBERT embeddings produced better cluster separation than TF-IDF.
- K-Means performed better than DBSCAN.
- DBSCAN was highly sensitive to parameter settings.
- UMAP produced clearer global cluster structures than t-SNE.

---

## Installation

### Clone the repository

```bash
git clone https://github.com/your-username/text-data-tasks.git
cd text-data-tasks
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebook.ipynb
```

---

## Example Libraries Used

```python
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from xgboost import XGBClassifier
```

---

## Conclusion

The experiments demonstrate that transformer-based embeddings such as SBERT significantly outperform traditional TF-IDF features in semantic understanding tasks. Classification achieved very high accuracy, while clustering remained more challenging due to overlap between joke categories.

Visualization techniques such as UMAP and t-SNE helped reveal the structure of embedding spaces and relationships between joke classes.

---
