import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

# %%
# 1. Load & Initial Inspection
df = pd.read_csv("data/f1_stats_500.csv")
print(f"Original shape: {df.shape}")
print(df.head())
df.info()

# %%
# 2. Data Cleaning & Problem Identification
missing_counts = df.isnull().sum()
print("\nMissing values per column:\n", missing_counts)
n_duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows: {n_duplicates}")
pos_min, pos_max = df['Position'].min(), df['Position'].max()
print(f"\nPosition range: {pos_min} – {pos_max}")
print("AvgPitStopTime stats:\n", df['AvgPitStopTime'].describe())
for col in ['Circuit','Driver','Constructor']:
    print(f"Unique values in {col}: {df[col].nunique()}")

median_time = df['AvgPitStopTime'].median()
df['AvgPitStopTime'].fillna(median_time, inplace=True)
print(f"\nFilled missing AvgPitStopTime with median: {median_time}")

df['fast_pitstop'] = np.where(df['AvgPitStopTime'] < median_time, 'Fast', 'Slow')
for orig, disp in zip(
    ['Circuit','Driver','Constructor'],
    ['Circuit_display','Driver_display','Constructor_display']
):
    df[disp] = df[orig]

# %%
# 3. One-Hot Encoding for Categorical Variables
cat_cols = ['Circuit', 'Driver', 'Constructor']
ohe = OneHotEncoder(sparse_output=False)
ohe_matrix = ohe.fit_transform(df[cat_cols])
ohe_df = pd.DataFrame(
    ohe_matrix,
    columns=ohe.get_feature_names_out(cat_cols),
    index=df.index
)
df_encoded = pd.concat([df.drop(columns=cat_cols), ohe_df], axis=1)
print(f"\nEncoded shape: {df_encoded.shape}")

# %%
# 4. Visualization Functions (inline display only)
def create_pitstop_histogram(data):
    fig = px.histogram(
        data,
        x='AvgPitStopTime',
        nbins=50,
        title='Distribution of Average Pit Stop Times'
    )
    fig.show()

def create_position_scatter(data):
    fig = px.scatter(
        data,
        x='Position',
        y='AvgPitStopTime',
        color='fast_pitstop',
        title='Position vs. Average Pit Stop Time',
        labels={
            'Position':'Finishing Position',
            'AvgPitStopTime':'Average Pit Stop Time (s)'
        },
        hover_data={
            'Season':True,
            'Circuit_display':True,
            'Driver_display':True,
            'Constructor_display':True,
            'Position':True,
            'AvgPitStopTime':':.2f'
        }
    )
    fig.show()

def create_correlation_heatmap(data):
    num_cols = data.select_dtypes(include=np.number).columns
    corr = data[num_cols].corr()
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect='auto',
        title='Correlation Matrix of Numerical Features'
    )
    fig.show()

def create_dim_reduction_plots(data):
    exclude = {
        'fast_pitstop',
        'Circuit_display',
        'Driver_display',
        'Constructor_display'
    }
    features = [c for c in data.columns if c not in exclude]
    X = StandardScaler().fit_transform(data[features])

    # PCA
    pca_coords = PCA(n_components=2, random_state=42).fit_transform(X)
    pca_df = pd.DataFrame(
        pca_coords,
        columns=['PCA_1','PCA_2'],
        index=data.index
    )
    pca_df[['fast_pitstop','Circuit','Driver','Constructor']] = data[
        ['fast_pitstop','Circuit_display','Driver_display','Constructor_display']
    ]
    fig_pca = px.scatter(
        pca_df,
        x='PCA_1',
        y='PCA_2',
        color='fast_pitstop',
        title='PCA of Pit Stop Features',
        hover_data=['Circuit','Driver','Constructor']
    )
    fig_pca.show()

    # t-SNE
    tsne_coords = TSNE(
        n_components=2,
        random_state=42,
        init='pca',
        learning_rate='auto'
    ).fit_transform(X)
    tsne_df = pd.DataFrame(
        tsne_coords,
        columns=['TSNE_1','TSNE_2'],
        index=data.index
    )
    tsne_df[['fast_pitstop','Circuit','Driver','Constructor']] = data[
        ['fast_pitstop','Circuit_display','Driver_display','Constructor_display']
    ]
    fig_tsne = px.scatter(
        tsne_df,
        x='TSNE_1',
        y='TSNE_2',
        color='fast_pitstop',
        title='t-SNE of Pit Stop Features',
        hover_data=['Circuit','Driver','Constructor']
    )
    fig_tsne.show()

# %%
# 5. Clustering Functions (inline display only)
def create_clustering_plots(data):
    exclude = {
        'fast_pitstop',
        'Circuit_display',
        'Driver_display',
        'Constructor_display'
    }
    features = [c for c in data.columns if c not in exclude]
    X = StandardScaler().fit_transform(data[features])
    y_true = np.where(data['fast_pitstop']=='Fast', 1, 0)

    # Use t-SNE for 2D visualization
    vis_coords = TSNE(
        n_components=2,
        random_state=42,
        init='pca',
        learning_rate='auto'
    ).fit_transform(X)
    vis_df = pd.DataFrame(
        vis_coords,
        columns=['Dim1','Dim2'],
        index=data.index
    )
    vis_df['fast_pitstop'] = data['fast_pitstop']

    # K-Means
    km_labels = KMeans(n_clusters=2, random_state=42).fit_predict(X)
    ari_km = adjusted_rand_score(y_true, km_labels)
    vis_df['km_cluster'] = km_labels.astype(str)
    fig_km = px.scatter(
        vis_df,
        x='Dim1',
        y='Dim2',
        color='km_cluster',
        title=f'K-Means Clusters (ARI={ari_km:.2f})',
        hover_data=['fast_pitstop']
    )
    fig_km.show()

    # DBSCAN
    db_labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
    ari_db = adjusted_rand_score(y_true, db_labels)
    vis_df['db_cluster'] = db_labels.astype(str)
    fig_db = px.scatter(
        vis_df,
        x='Dim1',
        y='Dim2',
        color='db_cluster',
        title=f'DBSCAN Clusters (ARI={ari_db:.2f})',
        hover_data=['fast_pitstop']
    )
    fig_db.show()

    # Hierarchical
    hc_labels = AgglomerativeClustering(n_clusters=2).fit_predict(X)
    ari_hc = adjusted_rand_score(y_true, hc_labels)
    vis_df['hc_cluster'] = hc_labels.astype(str)
    fig_hc = px.scatter(
        vis_df,
        x='Dim1',
        y='Dim2',
        color='hc_cluster',
        title=f'Hierarchical Clusters (ARI={ari_hc:.2f})',
        hover_data=['fast_pitstop']
    )
    fig_hc.show()

    # Print ARI scores summary
    print('\nAdjusted Rand Index (ARI) scores:')
    print(f'  K-Means:      {ari_km:.3f}')
    print(f'  DBSCAN:       {ari_db:.3f}')
    print(f'  Hierarchical: {ari_hc:.3f}')

# %%
# 6. Generate All Plots Inline
if __name__ == '__main__':
    create_pitstop_histogram(df_encoded)
    create_position_scatter(df_encoded)
    create_correlation_heatmap(df_encoded)
    create_dim_reduction_plots(df_encoded)
    create_clustering_plots(df_encoded)
    print("All visualizations displayed.")
