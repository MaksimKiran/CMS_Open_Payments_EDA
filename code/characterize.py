import numpy as np
import pandas as pd
from pathlib import Path

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

COMPANY = "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name"
SPECIALTY = "Covered_Recipient_Specialty_1"
PHYSICIAN = "Covered_Recipient_Profile_ID"
AMOUNT = "Total_Amount_of_Payment_USDollars"
TYPE = "Covered_Recipient_Type"
NATURE = "Nature_of_Payment_or_Transfer_of_Value"

def gini(v):  # same formula as stats.py
    v = np.sort(np.asarray(v))
    return (2 * np.sum(np.arange(1, len(v) + 1) * v) - (len(v) + 1) * v.sum()) / (len(v) * v.sum())

def top10_share(v):  # share of the specialty's money received by its top 10% of recipients
    v = np.sort(np.asarray(v))[::-1]
    return v[:max(1, int(len(v) * 0.1))].sum() / v.sum()

def shares(df, col, prefix, keep=None):  # share of each specialty's money going through each value of col
    t = df.groupby([SPECIALTY, col], observed=True)[AMOUNT].sum().unstack(fill_value=0)
    t = t.div(t.sum(axis=1), axis=0)
    t = t[t.mean().nlargest(keep).index] if keep else t
    t.columns = [f"{prefix}: {str(c).replace('Covered Recipient ', '')[:28]}" for c in t.columns]
    return t

# One row per specialty, calculated in memory from the clean data and the earlier result tables
df = pd.read_parquet(DATA_DIR / "general_payments_2024_clean.parquet", columns=[PHYSICIAN, SPECIALTY, TYPE, NATURE, AMOUNT])
rt = df.groupby([SPECIALTY, PHYSICIAN], observed=True)[AMOUNT].sum().reset_index()
rt = rt[rt[AMOUNT] > 0]
conc = rt.groupby(SPECIALTY)[AMOUNT].agg(n_recipients="size", gini=gini, top1_share=lambda v: v.max() / v.sum(), top10_share=top10_share)
clusters = pd.read_csv(DATA_DIR / "clustering" / "specialty_clusters.csv", keep_default_na=False).set_index(SPECIALTY)
net = pd.read_csv(DATA_DIR / "network" / "nodes.csv", keep_default_na=False).set_index("node")
emb = pd.read_csv(DATA_DIR / "embedding" / "embeddings.csv", usecols=["node", "specialty_cluster", "all_nodes_cluster"],
                  keep_default_na=False, na_values=[""]).set_index("node")
cs = pd.read_csv(DATA_DIR / "aggregates" / "company_specialty.csv", keep_default_na=False)

sp = clusters[["cluster", "n_payments", "n_companies", "mean_amount"]].copy()
sp["total_amount_M"] = clusters["total_amount"] / 1e6
sp = sp.join(conc).join(shares(df, TYPE, "type")).join(shares(df, NATURE, "nature", keep=3))
sp["pay_per_recipient"] = sp["n_payments"] / sp["n_recipients"]
sp["net_degree"] = net["degree"]
sp["net_weighted_degree"] = net["weighted_degree"]
sp["louvain"] = net["community"]
sp["n2v_cluster"] = emb["specialty_cluster"].reindex(sp.index).astype("Int64")
metrics = [c for c in sp.columns if c not in ("cluster", "louvain", "n2v_cluster")]
del df

def describe(name, col):
    print(f"\n{'=' * 25} {name} {'=' * 25}")
    prof = sp.groupby(col)[metrics].median().T
    prof["ALL"] = sp[metrics].median()
    print("Median of each metric per cluster (ALL = all specialties):\n", prof.to_string())
    for c, g in sp.groupby(col):
        spec_cs = cs[cs[SPECIALTY].isin(g.index)].groupby(COMPANY)["total_amount"].sum()
        print(f"\nCluster {c}: {len(g)} specialties")
        print("  largest by money:", g.nlargest(5, "total_amount_M").index.tolist())
        print("  Louvain communities of its specialties:", g["louvain"].value_counts().to_dict())
        print("  top companies (share of the cluster's money):", (spec_cs.nlargest(3) / spec_cs.sum()).round(3).to_dict())

describe("OLD clusters (clustering.py)", "cluster")
describe("NEW clusters (node2vec K-means)", "n2v_cluster")

# All-node clusters (companies and specialties together), compared with the Louvain communities
print(f"\n{'=' * 25} NEW clusters of ALL nodes (node2vec) {'=' * 25}")
net["all_cluster"] = emb["all_nodes_cluster"]
for c, g in net.groupby("all_cluster"):
    comp, spec = g[g["kind"] == "company"], g[g["kind"] == "specialty"]
    print(f"\nCluster {c}: {len(comp)} companies, {len(spec)} specialties; median company degree {comp['degree'].median():.0f}")
    print("  Louvain communities:", g["community"].value_counts().to_dict())
    print("  top companies:", comp.nlargest(5, "weighted_degree").index.tolist())
    print("  top specialties:", spec.nlargest(5, "weighted_degree").index.tolist())
