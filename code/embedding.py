import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from node2vec import Node2Vec
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from pathlib import Path

pd.set_option("display.width", 200)

DIMENSIONS = 64
WALK_LENGTH = 30
NUM_WALKS = 100
P, Q = 1, 1             # neutral walks, no extra tuning
SEED, CHECK_SEED = 42, 7
K_SPECIALTIES = 5       # same k as clustering.py
K_ALL = 6               # same number as the Louvain communities
TOP_N = 5
FOCUS = ["Internal Medicine", "Dentist", "Independent Medical Examiner"]

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
VIS_DIR = PROJECT_DIR / "visualizations" / "embedding"
OUT_DIR = DATA_DIR / "embedding"
for d in (VIS_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

COMPANY = "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name"
SPECIALTY = "Covered_Recipient_Specialty_1"

# Same graph as network.py: company-specialty edges weighted by log(1 + total amount)
cs = pd.read_csv(DATA_DIR / "aggregates" / "company_specialty.csv", keep_default_na=False)
cs = cs[cs["total_amount"] > 0].copy()
cs["weight"] = np.log1p(cs["total_amount"])
G = nx.from_pandas_edgelist(cs, COMPANY, SPECIALTY, edge_attr="weight")
specialties = sorted(cs[SPECIALTY].unique())
companies = sorted(cs[COMPANY].unique())
nodes = specialties + companies
print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

def train(seed):
    n2v = Node2Vec(G, dimensions=DIMENSIONS, walk_length=WALK_LENGTH, num_walks=NUM_WALKS, p=P, q=Q,
                   weight_key="weight", workers=1, seed=seed, quiet=True)
    model = n2v.fit(window=10, min_count=1, seed=seed)
    return pd.DataFrame([model.wv[n] for n in nodes], index=nodes)

def kmeans(x, k):
    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(x)

def compare(text, a, b):
    print(f"  {text}: ARI = {adjusted_rand_score(a, b):.3f}, NMI = {normalized_mutual_info_score(a, b):.3f}")

# Embeddings and clusters in the embedding space
emb = train(SEED)
spec_labels = kmeans(emb.loc[specialties], K_SPECIALTIES)
all_labels = kmeans(emb.loc[nodes], K_ALL)
print(f"\nnode2vec K-means (k={K_SPECIALTIES}) on specialties: silhouette = "
      f"{silhouette_score(emb.loc[specialties], spec_labels):.3f}, sizes = {np.bincount(spec_labels).tolist()}")

# Comparison with the previous clustering (clustering.py) and the Louvain communities (network.py)
old = pd.read_csv(DATA_DIR / "clustering" / "specialty_clusters.csv", keep_default_na=False)
old = old.set_index(SPECIALTY)["cluster"].reindex(specialties)
louvain = pd.read_csv(DATA_DIR / "network" / "nodes.csv", keep_default_na=False).set_index("node")["community"]
print("\nAgreement (0 = none, 1 = identical):")
compare("specialties: node2vec vs old K-means", old.values, spec_labels)
compare("all nodes: node2vec vs Louvain", louvain.reindex(nodes).values, all_labels)
print("\nOld K-means cluster (rows) vs node2vec cluster (columns):")
print(pd.crosstab(old.values, spec_labels, rownames=["old"], colnames=["node2vec"]).to_string())

# Stability check: train again with another seed and compare the two clusterings
emb2 = train(CHECK_SEED)
print(f"\nStability (seed {SEED} vs seed {CHECK_SEED}):")
compare("specialties", spec_labels, kmeans(emb2.loc[specialties], K_SPECIALTIES))
compare("all nodes", all_labels, kmeans(emb2.loc[nodes], K_ALL))

# Nearest neighbors (cosine similarity) of the focus specialties
unit = pd.DataFrame(normalize(emb.loc[specialties]), index=specialties)
for s in FOCUS:
    sims = (unit @ unit.loc[s]).drop(s).nlargest(TOP_N).to_frame("cosine")
    sims["old_cluster"] = old.reindex(sims.index).values
    print(f"\nClosest specialties to {s} (old cluster of {s}: {old[s]}):\n", sims.round(3).to_string())

# Figure 1: 2D map of the specialties, same points colored by the old and by the new clusters
xy = TSNE(n_components=2, perplexity=15, random_state=SEED).fit_transform(emb.loc[specialties])
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, labels, title in [(axes[0], old.values, "Old K-means (payment profile)"),
                          (axes[1], spec_labels, "node2vec K-means (who pays whom)")]:
    ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=45)
    for s in FOCUS:
        ax.annotate(s, xy[specialties.index(s)], fontsize=9)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig(VIS_DIR / "embedding_specialties_map.png", dpi=150)
plt.close()

# Figure 2: 2D map of all nodes, colored by Louvain community
xy_all = TSNE(n_components=2, perplexity=30, random_state=SEED).fit_transform(emb.loc[nodes])
colors = louvain.reindex(nodes).values
is_spec = np.arange(len(nodes)) < len(specialties)
fig, ax = plt.subplots(figsize=(11, 9))
ax.scatter(xy_all[~is_spec, 0], xy_all[~is_spec, 1], c=colors[~is_spec], cmap="tab10", s=8, alpha=0.5)
ax.scatter(xy_all[is_spec, 0], xy_all[is_spec, 1], c=colors[is_spec], cmap="tab10", s=60, marker="s", edgecolors="k")
ax.set_title("node2vec map of all nodes: companies (dots), specialties (squares); color = Louvain community")
ax.axis("off")
plt.tight_layout()
plt.savefig(VIS_DIR / "embedding_all_nodes_map.png", dpi=150)
plt.close()

# One CSV: embeddings and cluster labels (training is slow, so we save it)
out = emb.loc[nodes].copy()
out.columns = [f"dim_{i}" for i in range(DIMENSIONS)]
out.insert(0, "kind", ["specialty"] * len(specialties) + ["company"] * len(companies))
out["specialty_cluster"] = pd.Series(spec_labels, index=specialties)  # empty for companies
out["all_nodes_cluster"] = all_labels
out.index.name = "node"
out.to_csv(OUT_DIR / "embeddings.csv")
print("\nSaved embeddings.csv to", OUT_DIR, "and figures to", VIS_DIR)