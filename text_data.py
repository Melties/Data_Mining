import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import adjusted_rand_score

encoded_labels = None

def plot_2d(emb2d: np.ndarray, labels: list, title: str):
    plt.figure(figsize=(10, 6))
    unique = sorted(set(labels))
    for lbl in unique:
        idx = [i for i, y in enumerate(labels) if y == lbl]
        plt.scatter(emb2d[idx, 0], emb2d[idx, 1], label=lbl, alpha=0.7)
    plt.title(title)
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="ClassLabel")
    plt.tight_layout()
    plt.show()

df = pd.read_csv('data/jokes_dataset.csv')
texts = df['Joke'].tolist()
labels = df['ClassLabel'].tolist()

# Encode labels to integers
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

print(f"Loaded {len(texts)} jokes across {len(label_encoder.classes_)} classes.")

# TF-IDF embeddings
tfidf = TfidfVectorizer(max_features=1000)
X_tfidf = tfidf.fit_transform(texts).toarray()
print("TF-IDF embeddings shape:", X_tfidf.shape)

# SBERT deep embeddings
sbert_model = SentenceTransformer('all-mpnet-base-v2')
X_sbert = sbert_model.encode(texts, batch_size=32, show_progress_bar=True)
print("SBERT embeddings shape:", X_sbert.shape)

embeddings = {
    'TF-IDF': X_tfidf,
    'SBERT' : X_sbert
}

reduced = {}

for name, X in embeddings.items():
    print(f"\n--- {name} Embeddings ---")

    # PCA (2D)
    emb_pca2 = PCA(n_components=2, random_state=42).fit_transform(X)
    plot_2d(emb_pca2, labels, f"{name} + PCA (2D)")

    # PCA (50D for downstream TSNE/UMAP)
    X_pca50 = PCA(n_components=50, random_state=42).fit_transform(X)

    # t-SNE (2D)
    emb_tsne2 = TSNE(n_components=2, random_state=42, init='random').fit_transform(X_pca50)
    plot_2d(emb_tsne2, labels, f"{name} + t-SNE (2D)")

    # UMAP (2D)
    emb_umap2 = umap.UMAP(
        n_components=2,
        random_state=42,
        n_jobs=-1,
        min_dist=0.1,
        n_neighbors=30,
        init='spectral'
    ).fit_transform(X_pca50)
    plot_2d(emb_umap2, labels, f"{name} + UMAP (2D)")

    # store reduced for classification
    reduced[name] = X_pca50 

for name, X in embeddings.items():
    print(f"\n--- Classification on {name} Embeddings ---")
    
    y = encoded_labels

    # split whole embeddings
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # split reduced
    Xr_train, Xr_test, _, _ = train_test_split(
        reduced[name], y, test_size=0.2, stratify=y, random_state=42
    )

    # KNN on whole
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    y_knn = knn.predict(X_test)
    print(f"{name} KNN-whole: Acc={accuracy_score(y_test, y_knn):.4f}, F1={f1_score(y_test, y_knn, average='macro'):.4f}")

    # KNN on reduced
    knn_r = KNeighborsClassifier(n_neighbors=5)
    knn_r.fit(Xr_train, y_train)
    y_knnr = knn_r.predict(Xr_test)
    print(f"{name} KNN-reduced: Acc={accuracy_score(y_test, y_knnr):.4f}, F1={f1_score(y_test, y_knnr, average='macro'):.4f}")

    # XGBoost on whole
    xgb = XGBClassifier(eval_metric='logloss', random_state=42)
    xgb.fit(X_train, y_train)
    y_xgb = xgb.predict(X_test)
    print(f"{name} XGB-whole: Acc={accuracy_score(y_test, y_xgb):.4f}, F1={f1_score(y_test, y_xgb, average='macro'):.4f}")

    # XGBoost on reduced
    xgb_r = XGBClassifier(eval_metric='logloss', random_state=42)
    xgb_r.fit(Xr_train, y_train)
    y_xgbr = xgb_r.predict(Xr_test)
    print(f"{name} XGB-reduced: Acc={accuracy_score(y_test, y_xgbr):.4f}, F1={f1_score(y_test, y_xgbr, average='macro'):.4f}")

    # sample predictions
    print("\nSample predictions:")
    for i in range(5):
        idx = X_test.shape[0] - 1 - i
        text = texts[X_train.shape[0] + idx]
        true = label_encoder.inverse_transform([y_test[idx]])[0]
        pred_knn = label_encoder.inverse_transform([knn.predict([X_test[idx]])[0]])[0]
        pred_xgb = label_encoder.inverse_transform([xgb.predict([X_test[idx]])[0]])[0]
        print(f"  Joke: \"{text[:50]}...\" | True: {true} | KNN: {pred_knn} | XGB: {pred_xgb}")

#CLUSTERING
def clustering_pipeline(X_emb: np.ndarray, labels: np.ndarray, name: str):
    for red_name, reducer in [('t-SNE', TSNE(n_components=2, random_state=42)),
                              ('UMAP', umap.UMAP(n_components=2, random_state=42))]:
        X_red = reducer.fit_transform(X_emb)

        # KMeans clustering
        km = KMeans(n_clusters=len(np.unique(labels)), random_state=42).fit(X_emb)
        km_labels = km.labels_
        ari_km = adjusted_rand_score(labels, km_labels)
        plot_2d(X_red, km_labels, f"{name} + {red_name} + KMeans (ARI={ari_km:.2f})")

        # DBSCAN clustering
        db = DBSCAN(eps=1.0, min_samples=5).fit(X_emb)
        db_labels = db.labels_
        ari_db = adjusted_rand_score(labels, db_labels)
        plot_2d(X_red, db_labels, f"{name} + {red_name} + DBSCAN (ARI={ari_db:.2f})")

        print(f"{name} + {red_name} → KMeans ARI: {ari_km:.3f}, DBSCAN ARI: {ari_db:.3f}\n")

print("\n=== Clustering Analysis ===")
for name, X_emb in embeddings.items():
    print(f"--- Clustering for {name} embeddings ---")
    clustering_pipeline(X_emb, encoded_labels, name)























