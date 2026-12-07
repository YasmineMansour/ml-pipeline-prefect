import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import warnings
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")
df = pd.read_csv("diabetic_data.csv", na_values="?", keep_default_na=False, low_memory=False)
print("Dimensions :", df.shape)
df.head()
print(df.dtypes.value_counts())
id_cols   = ["encounter_id", "patient_nbr"]
code_cols = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
num_cols  = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
             "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
target    = "readmitted"
cat_cols  = [c for c in df.columns if c not in id_cols + code_cols + num_cols + [target]]
print(f"\nIdentifiants : {len(id_cols)} | Codes catégoriels : {len(code_cols)} | "
      f"Numériques : {len(num_cols)} | Catégorielles : {len(cat_cols)} | Cible : 1")
with open("IDS_mapping.csv", encoding="utf-8") as f:
    blocs = f.read().strip().split("\n,\n")
mappings = {}
for bloc in blocs:
    t = pd.read_csv(StringIO(bloc), dtype=str, keep_default_na=False)   # garde "NULL" comme texte
    col = t.columns[0]
    mappings[col] = dict(zip(t[col].astype(int), t["description"].str.strip()))
for col, m in mappings.items():
    print(f"{col} : {len(m)} codes  ->  ex. {list(m.items())[:3]}")
for col, m in mappings.items():
    manquants = set(df[col].unique()) - set(m.keys())
    print(f"{col:26s} codes sans libellé : {manquants if manquants else 'aucun'}")
print(df["readmitted"].value_counts())
print()
print((df["readmitted"].value_counts(normalize=True) * 100).round(1))
manquants = df.isna().mean().mul(100).round(2)
manquants[manquants > 0].sort_values(ascending=False)
print("Lignes dupliquées        :", df.duplicated().sum())
print("Hospitalisations uniques :", df["encounter_id"].nunique())
print("Patients uniques         :", df["patient_nbr"].nunique())
nunique = df.nunique()
print("\nColonnes constantes :", nunique[nunique == 1].index.tolist())
print("Colonnes au nom dupliqué :", df.columns[df.columns.duplicated()].tolist())
cols = df.columns.tolist()
print("Colonnes au contenu identique :",
      [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:] if df[a].equals(df[b])])
stats = df[num_cols].describe().T
stats["skew"] = df[num_cols].skew()
stats["% de zéros"] = (df[num_cols] == 0).mean() * 100
stats.round(2)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.flatten(), num_cols):
    sns.histplot(df[col], bins=30, ax=ax, color="steelblue")
    ax.set_title(f"{col}\nskew = {df[col].skew():.2f}")
    ax.set_xlabel("")
plt.suptitle("Distribution des variables numériques", fontsize=16)
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.flatten(), num_cols):
    sns.boxplot(x=df[col], ax=ax, color="lightcoral")
    ax.set_title(col)
    ax.set_xlabel("")
plt.suptitle("Boxplots : repérage des valeurs extrêmes", fontsize=16)
plt.tight_layout()
plt.show()
for col in num_cols:
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    n_out = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
    print(f"{col:22s} : {n_out:6d} outliers ({n_out / len(df) * 100:.1f} %)")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
sns.countplot(x="age", data=df, ax=axes[0], color="steelblue", order=sorted(df["age"].unique()))
axes[0].set_title("Âge"); axes[0].tick_params(axis="x", rotation=45)
sns.countplot(x="gender", data=df, ax=axes[1], color="steelblue")
axes[1].set_title("Sexe")
sns.countplot(y="race", data=df, ax=axes[2], color="steelblue", order=df["race"].value_counts().index)
axes[2].set_title("Origine (race)")
plt.tight_layout()
plt.show()
print(df["gender"].value_counts())
df_lab = df.copy()
for col, m in mappings.items():
    df_lab[col.replace("_id", "")] = df_lab[col].map(m)
fig, axes = plt.subplots(3, 1, figsize=(12, 14))
for ax, col in zip(axes, ["admission_type", "admission_source", "discharge_disposition"]):
    top = df_lab[col].value_counts().head(8)
    sns.barplot(x=top.values, y=top.index, ax=ax, color="steelblue")
    ax.set_title(col); ax.set_xlabel("Nombre d'hospitalisations"); ax.set_ylabel("")
plt.tight_layout()
plt.show()
decedes = df["discharge_disposition_id"].isin([11, 19, 20, 21])
print("Patients décédés :", decedes.sum())
print(df.loc[decedes, "readmitted"].value_counts())
meds = df.loc[:, "metformin":"metformin-pioglitazone"].columns
usage = (df[meds] != "No").mean().mul(100).sort_values(ascending=False)
plt.figure(figsize=(10, 7))
sns.barplot(x=usage.values, y=usage.index, color="steelblue")
plt.title("% des hospitalisations où chaque médicament est prescrit")
plt.xlabel("%"); plt.ylabel("")
plt.tight_layout()
plt.show()
for col in ["medical_specialty", "diag_1", "diag_2", "diag_3", "payer_code"]:
    print(f"{col:18s} : {df[col].nunique()} catégories")
print()
print(df["A1Cresult"].value_counts())
print(df["max_glu_serum"].value_counts())
df_lab["readmit_30"] = (df_lab["readmitted"] == "<30").astype(int)
moy = df_lab["readmit_30"].mean() * 100
print(f"Taux global de réadmission <30 j : {moy:.1f} %")
df_lab.groupby("readmit_30")[num_cols].mean().T.round(2)
df_lab["inpatient_cap"] = df_lab["number_inpatient"].clip(upper=5)
taux = df_lab.groupby("inpatient_cap")["readmit_30"].mean().mul(100)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(x=taux.index, y=taux.values, ax=axes[0], color="steelblue")
axes[0].axhline(moy, color="red", linestyle="--", label=f"Moyenne ({moy:.1f} %)")
axes[0].set_title("% réadmis <30 j selon le nb d'hospitalisations passées")
axes[0].set_xlabel("number_inpatient (5 = 5 ou plus)"); axes[0].set_ylabel("%"); axes[0].legend()
sns.boxplot(x="readmit_30", y="time_in_hospital", data=df_lab, ax=axes[1], color="lightcoral")
axes[1].set_xticks([0, 1], ["Non réadmis", "Réadmis <30 j"]); axes[1].set_xlabel("")
axes[1].set_title("Durée de séjour selon la réadmission")
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col in zip(axes, ["age", "A1Cresult"]):
    t = df_lab.groupby(col)["readmit_30"].mean().mul(100)
    sns.barplot(x=t.index, y=t.values, ax=ax, color="steelblue")
    ax.axhline(moy, color="red", linestyle="--")
    ax.set_title(f"% réadmis <30 j selon {col}"); ax.set_ylabel("%")
    ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()
top = df_lab["discharge_disposition"].value_counts().head(8).index
(df_lab[df_lab["discharge_disposition"].isin(top)]
   .groupby("discharge_disposition")["readmit_30"].mean().mul(100).round(1).sort_values())
plt.figure(figsize=(9, 7))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Corrélations entre variables numériques")
plt.tight_layout()
plt.show()
df = pd.read_csv("diabetic_data.csv", na_values="?", keep_default_na=False, low_memory=False)
print("Avant préparation :", df.shape)
deces = [11, 19, 20, 21]
df = df[~df["discharge_disposition_id"].isin(deces)]
df = df[df["gender"] != "Unknown/Invalid"]
df = df.drop(columns=["examide", "citoglipton"])
print("Après 4.1 :", df.shape)
y_tmp = (df["readmitted"] == "<30")
for col in ["medical_specialty", "race", "payer_code"]:
    t = y_tmp.groupby(df[col].isna()).mean().mul(100).round(1)
    print(f"{col:18s} présente : {t[False]} %  |  manquante : {t[True]} %")
df = df.drop(columns=["weight", "payer_code"])
df["race"] = df["race"].fillna("Unknown")
df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")
df[["diag_1", "diag_2", "diag_3"]] = df[["diag_1", "diag_2", "diag_3"]].fillna("Missing")
inconnus = {
    "admission_type_id":        [5, 6, 8],
    "discharge_disposition_id": [18, 25, 26],
    "admission_source_id":      [9, 15, 17, 20, 21],
}
for col, codes in inconnus.items():
    df[col] = df[col].replace(codes, 0)
print("Après 4.2 :", df.shape, "| valeurs manquantes restantes :", df.isna().sum().sum())
def groupe_diag(code):
    if code == "Missing":
        return "Missing"
    if code.startswith(("V", "E")):          # codes V (facteurs de santé) et E (causes externes)
        return "Other"
    x = float(code)
    if int(x) == 250:                         return "Diabetes"
    if 390 <= x <= 459 or int(x) == 785:      return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:      return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:      return "Digestive"
    if 580 <= x <= 629 or int(x) == 788:      return "Genitourinary"
    if 710 <= x <= 739:                       return "Musculoskeletal"
    if 800 <= x <= 999:                       return "Injury"
    if 140 <= x <= 239:                       return "Neoplasms"
    return "Other"
for col in ["diag_1", "diag_2", "diag_3"]:
    df[col] = df[col].apply(groupe_diag)
y_tmp = (df["readmitted"] == "<30")
(y_tmp.groupby(df["diag_1"]).agg(["count", "mean"])
      .assign(mean=lambda t: (t["mean"] * 100).round(1))
      .rename(columns={"count": "patients", "mean": "% réadmis"})
      .sort_values("patients", ascending=False))
def groupe_specialite(s):
    if s in ["Unknown", "InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice"]:
        return s
    if s.startswith("Cardiology"):   return "Cardiology"
    if "Surg" in s:                  return "Surgery"
    if s.startswith("Orthopedics"):  return "Orthopedics"
    return "Other"
df["medical_specialty"] = df["medical_specialty"].apply(groupe_specialite)
df["medical_specialty"].value_counts()
admission_type_map = {1: "Emergency", 2: "Urgent", 3: "Elective", 0: "Unknown"}
df["admission_type"] = df["admission_type_id"].map(admission_type_map).fillna("Unknown")
admission_source_map = {7: "Emergency",
                        1: "Referral", 2: "Referral", 3: "Referral",
                        4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
                        18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
                        0: "Unknown"}
df["admission_source"] = df["admission_source_id"].map(admission_source_map).fillna("Unknown")
discharge_map = {1: "Home", 6: "Home_health", 8: "Home_health", 3: "SNF", 22: "Rehab",
                 13: "Hospice", 14: "Hospice", 7: "Left_AMA", 0: "Unknown"}
df["discharge_disposition"] = df["discharge_disposition_id"].map(discharge_map).fillna("Other_transfer")
df = df.drop(columns=["admission_type_id", "admission_source_id", "discharge_disposition_id"])
y_tmp = (df["readmitted"] == "<30")
(y_tmp.groupby(df["discharge_disposition"]).agg(["count", "mean"])
      .assign(mean=lambda t: (t["mean"] * 100).round(1))
      .rename(columns={"count": "patients", "mean": "% réadmis"})
      .sort_values("patients", ascending=False))
df["deja_hospitalise"] = (df["number_inpatient"] > 0).astype(int)
df["total_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
meds = df.loc[:, "metformin":"metformin-pioglitazone"].columns
df["nb_med_changes"] = df[meds].isin(["Up", "Down"]).sum(axis=1)       # AVANT de supprimer les rares
df["nb_meds_diabete"] = (df[meds] != "No").sum(axis=1)
y_tmp = (df["readmitted"] == "<30")
for col, cap in [("deja_hospitalise", None), ("total_visits", 5), ("nb_med_changes", 3), ("nb_meds_diabete", 4)]:
    s = df[col] if cap is None else df[col].clip(upper=cap)
    print(col, (y_tmp.groupby(s).mean() * 100).round(1).to_dict())
meds_garder = ["insulin", "metformin", "glipizide", "glyburide",
               "pioglitazone", "rosiglitazone", "glimepiride"]
df = df.drop(columns=[m for m in meds if m not in meds_garder])
age_map = {f"[{10*i}-{10*(i+1)})": 10*i + 5 for i in range(10)}
df["age"] = df["age"].map(age_map)
df["age"].value_counts().sort_index()
df["readmit_30"] = (df["readmitted"] == "<30").astype(int)
df = df.drop(columns=["readmitted"])
print(f"Taux de réadmission <30 j : {df['readmit_30'].mean() * 100:.2f} %")
num_base = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
            "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
print("Valeurs négatives :", (df[num_base] < 0).sum().sum())
masque = pd.Series(False, index=df.index)
for col in num_base:
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    masque |= (df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)
print(f"Lignes avec au moins un outlier : {masque.sum()} ({masque.mean() * 100:.1f} %)")
print(f"% réadmis chez ces patients : {df.loc[masque, 'readmit_30'].mean() * 100:.1f} %")
print(f"% réadmis chez les autres   : {df.loc[~masque, 'readmit_30'].mean() * 100:.1f} %")
df["number_diagnoses"] = df["number_diagnoses"].clip(upper=9)
hist_cols = ["number_outpatient", "number_emergency", "number_inpatient", "total_visits"]
for col in hist_cols:
    avant = df[col].skew()
    df[col] = np.log1p(df[col])
    print(f"{col:18s} skew avant = {avant:6.2f}   après = {df[col].skew():5.2f}")
print("Dimensions finales :", df.shape)
print("Valeurs manquantes :", df.isna().sum().sum())
df.to_csv("diabetic_data_clean.csv", index=False)
print("Fichier enregistré : diabetic_data_clean.csv")
df.head()
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
num_features = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                "total_visits", "nb_med_changes", "nb_meds_diabete"]
bin_features = ["deja_hospitalise"]
cat_features = ["race", "gender", "medical_specialty", "diag_1", "diag_2", "diag_3",
                "max_glu_serum", "A1Cresult",
                "metformin", "glimepiride", "glipizide", "glyburide",
                "pioglitazone", "rosiglitazone", "insulin",
                "change", "diabetesMed",
                "admission_type", "admission_source", "discharge_disposition"]
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), cat_features),
    ("bin", "passthrough", bin_features),
])   # les colonnes non listées (identifiants) sont exclues automatiquement
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
X = df.drop(columns=["readmit_30", "encounter_id", "patient_nbr"])
y = df["readmit_30"]
groups = df["patient_nbr"]
X_a, X_b, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
communs = set(groups.loc[X_a.index]) & set(groups.loc[X_b.index])
print(f"Split simple : {groups.loc[X_b.index].isin(communs).sum()} lignes du test sur {len(X_b)} "
      f"appartiennent à des patients déjà vus dans le train")
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X, y, groups=groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train = groups.iloc[train_idx]
print(f"Train : {len(X_train)} | Test : {len(X_test)}")
print(f"% réadmis — train : {y_train.mean() * 100:.2f} % | test : {y_test.mean() * 100:.2f} %")
print("Patients communs :", len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])))
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score,
                             roc_auc_score, average_precision_score)
def evaluer(nom, modele):
    y_pred = modele.predict(X_test)
    y_proba = modele.predict_proba(X_test)[:, 1]
    return {"Méthode": nom,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba)}
res = []
for nom, cw in [("Aucune correction", None), ("class_weight='balanced'", "balanced")]:
    m = Pipeline([("prep", preprocessor),
                  ("clf", LogisticRegression(max_iter=2000, class_weight=cw))]).fit(X_train, y_train)
    res.append(evaluer(nom, m))
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    for nom, s in [("SMOTE", SMOTE(random_state=42)), ("Sous-échantillonnage", RandomUnderSampler(random_state=42))]:
        m = ImbPipeline([("prep", preprocessor), ("s", s),
                         ("clf", LogisticRegression(max_iter=2000))]).fit(X_train, y_train)
        res.append(evaluer(nom, m))
except ImportError:
    print("imbalanced-learn non installé : comparaison SMOTE / sous-échantillonnage ignorée")
pd.DataFrame(res).round(3)
from sklearn.decomposition import PCA
Z = StandardScaler().fit_transform(df[num_features])
pca_full = PCA().fit(Z)
acp = pd.DataFrame({"valeur propre": pca_full.explained_variance_.round(3),
                    "% variance": (pca_full.explained_variance_ratio_ * 100).round(2),
                    "% cumulé": (pca_full.explained_variance_ratio_.cumsum() * 100).round(2)},
                   index=[f"PC{i + 1}" for i in range(len(num_features))])
print("Critère de Kaiser (valeur propre > 1) :", (pca_full.explained_variance_ > 1).sum(), "composantes")
print("Composantes pour 80 % de variance   :", int(np.argmax(pca_full.explained_variance_ratio_.cumsum() >= 0.80)) + 1)
acp
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].bar(acp.index, acp["valeur propre"], color="steelblue")
axes[0].axhline(1, color="red", linestyle="--", label="Kaiser (= 1)")
axes[0].set_title("Éboulis des valeurs propres"); axes[0].legend()
axes[0].tick_params(axis="x", rotation=45)
coords = pca_full.components_[:2].T * np.sqrt(pca_full.explained_variance_[:2])
axes[1].add_patch(plt.Circle((0, 0), 1, fill=False, color="grey"))
for (x, y_), nom in zip(coords, num_features):
    axes[1].arrow(0, 0, x, y_, head_width=0.02, color="steelblue", length_includes_head=True)
    axes[1].text(x * 1.08, y_ * 1.08, nom, fontsize=9, ha="center")
axes[1].set_xlim(-1.1, 1.1); axes[1].set_ylim(-1.1, 1.1); axes[1].set_aspect("equal")
axes[1].axhline(0, color="grey", lw=0.5); axes[1].axvline(0, color="grey", lw=0.5)
axes[1].set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0] * 100:.0f} %)")
axes[1].set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1] * 100:.0f} %)")
axes[1].set_title("Cercle des corrélations")
plt.tight_layout()
plt.show()
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering
clust_features = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                  "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                  "nb_med_changes"]
X_clust = StandardScaler().fit_transform(df[clust_features])
rng = np.random.RandomState(42)
idx = rng.choice(len(X_clust), 10000, replace=False)   # échantillon pour la silhouette (calcul en n²)
K = range(2, 9)
inerties, silhouettes, dbs = [], [], []
for k in K:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_clust)
    inerties.append(km.inertia_)
    silhouettes.append(silhouette_score(X_clust[idx], km.labels_[idx]))
    dbs.append(davies_bouldin_score(X_clust, km.labels_))
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(list(K), inerties, marker="o"); axes[0].set_title("Méthode du coude (inertie)"); axes[0].set_xlabel("k")
axes[1].plot(list(K), silhouettes, marker="o", color="seagreen"); axes[1].set_title("Silhouette (max = mieux)"); axes[1].set_xlabel("k")
axes[2].plot(list(K), dbs, marker="o", color="darkorange"); axes[2].set_title("Davies-Bouldin (min = mieux)"); axes[2].set_xlabel("k")
plt.tight_layout()
plt.show()
pd.DataFrame({"k": list(K), "silhouette": np.round(silhouettes, 3), "Davies-Bouldin": np.round(dbs, 3)}).set_index("k").T
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
df["cluster"] = kmeans.fit_predict(X_clust)
centres = pd.DataFrame(kmeans.cluster_centers_, columns=clust_features)
plt.figure(figsize=(12, 3.5))
sns.heatmap(centres, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Centres des clusters (valeurs standardisées : 0 = moyenne)")
plt.ylabel("Cluster")
plt.tight_layout()
plt.show()
profil = df[clust_features + ["readmit_30"]].copy()
for col in ["number_outpatient", "number_emergency", "number_inpatient"]:
    profil[col] = np.expm1(profil[col])
profil["cluster"] = df["cluster"]
tab = profil.groupby("cluster").mean()
tab["readmit_30"] = tab["readmit_30"] * 100
tab = tab.round(2)
tab["taille (%)"] = (df["cluster"].value_counts(normalize=True).sort_index() * 100).round(1)
tab.rename(columns={"readmit_30": "% réadmis <30 j"}).T
ech = np.random.RandomState(1).choice(len(X_clust), 5000, replace=False)
cah = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_clust[ech])
print("ARI K-Means vs CAH (Ward), 5 000 patients :", round(adjusted_rand_score(df["cluster"].values[ech], cah), 3))
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_clust)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_2d[idx, 0], y=X_2d[idx, 1], hue=df["cluster"].values[idx],
                palette="Set1", s=10, alpha=0.6)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f} %) — lourdeur du séjour")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f} %) — historique de soins")
plt.title("Clusters projetés sur les 2 premières composantes (ACP)")
plt.tight_layout()
plt.show()
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
X_train = X_train.drop(columns=["cluster"], errors="ignore")
X_test = X_test.drop(columns=["cluster"], errors="ignore")
modeles = {
    "Dummy":                 DummyClassifier(strategy="most_frequent"),
    "Régression logistique": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Arbre de décision":     DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
    "Random Forest":         RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                                    class_weight="balanced", n_jobs=-1, random_state=42),
    "HistGradientBoosting":  HistGradientBoostingClassifier(learning_rate=0.05, max_depth=4, max_iter=300,
                                                            class_weight="balanced", random_state=42),
    "KNN":                   KNeighborsClassifier(n_neighbors=15),
}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
scoring = ["roc_auc", "recall", "precision", "f1"]
resultats_cv = []
for nom, modele in modeles.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", modele)])
    if nom == "KNN":   # KNN compare chaque patient à tous les autres : évalué sur 20 000 patients
        sub = X_train.sample(20000, random_state=42)
        s = cross_validate(pipe, sub, y_train.loc[sub.index], groups=g_train.loc[sub.index], cv=cv, scoring=scoring)
    else:
        s = cross_validate(pipe, X_train, y_train, groups=g_train, cv=cv, scoring=scoring)
    ligne = {"Modèle": nom}
    for m in scoring:
        ligne[m] = f"{s['test_' + m].mean():.3f} ± {s['test_' + m].std():.3f}"
    resultats_cv.append(ligne)
pd.DataFrame(resultats_cv)
from sklearn.feature_selection import SelectKBest, chi2, RFE
prep_chi2 = ColumnTransformer([
    ("num", "passthrough", num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ("bin", "passthrough", bin_features),
])
X_train_chi2 = prep_chi2.fit_transform(X_train)
skb = SelectKBest(score_func=chi2, k=20).fit(X_train_chi2, y_train)
scores_chi2 = pd.Series(skb.scores_, index=prep_chi2.get_feature_names_out()).sort_values(ascending=False)
top = scores_chi2.head(15)[::-1]
plt.figure(figsize=(8, 6))
plt.barh(top.index, top.values, color="steelblue")
plt.title("Filter : 15 variables au score χ² le plus élevé (train)"); plt.xlabel("score χ²")
plt.tight_layout(); plt.show()
cv3 = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
comparaison = []
for nom, etapes in [
    ("Toutes les variables (112)", [("prep", preprocessor),
                                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    ("30 variables (RFE)",         [("prep", preprocessor),
                                    ("rfe", RFE(LogisticRegression(max_iter=2000, class_weight="balanced"),
                                                n_features_to_select=30, step=10)),
                                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
]:
    s = cross_validate(Pipeline(etapes), X_train, y_train, groups=g_train, cv=cv3, scoring="roc_auc")
    comparaison.append({"Jeu de variables": nom, "ROC-AUC (CV)": round(s["test_score"].mean(), 4)})
pd.DataFrame(comparaison)
lignes = []
for d in [2, 4, 6, 8, 10, 15, None]:
    pipe = Pipeline([("prep", preprocessor),
                     ("clf", DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=42))])
    s = cross_validate(pipe, X_train, y_train, groups=g_train, cv=cv3, scoring="roc_auc", return_train_score=True)
    lignes.append({"max_depth": str(d), "AUC train": s["train_score"].mean(), "AUC validation": s["test_score"].mean()})
prof = pd.DataFrame(lignes)
ax = prof.plot(x="max_depth", y=["AUC train", "AUC validation"], marker="o", figsize=(8, 4.5))
ax.set_title("Arbre de décision : surapprentissage selon la profondeur"); ax.set_ylabel("ROC-AUC")
plt.tight_layout(); plt.show()
prof.round(3)
pipe_rf = Pipeline([("prep", preprocessor),
                    ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                   n_jobs=-1, random_state=42))])
grille = {"clf__min_samples_leaf": [5, 20, 50],
          "clf__max_features": ["sqrt", 0.3]}
gs = GridSearchCV(pipe_rf, grille, scoring="roc_auc", cv=cv3)
gs.fit(X_train, y_train, groups=g_train)
print("Meilleurs paramètres :", gs.best_params_, "| AUC :", round(gs.best_score_, 4))
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score"]].sort_values("mean_test_score", ascending=False)
modeles_finaux = {
    "Dummy":                 DummyClassifier(strategy="most_frequent"),
    "Régression logistique": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Arbre de décision":     DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
    "Random Forest":         RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1,
                                                    random_state=42,
                                                    min_samples_leaf=gs.best_params_["clf__min_samples_leaf"],
                                                    max_features=gs.best_params_["clf__max_features"]),
    "HistGradientBoosting":  HistGradientBoostingClassifier(learning_rate=0.05, max_depth=4, max_iter=300,
                                                            class_weight="balanced", random_state=42),
}
modeles_fit, lignes = {}, []
for nom, modele in modeles_finaux.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", modele)]).fit(X_train, y_train)
    modeles_fit[nom] = pipe
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    lignes.append({"Modèle": nom,
                   "Accuracy": accuracy_score(y_test, y_pred),
                   "Recall": recall_score(y_test, y_pred),
                   "Precision": precision_score(y_test, y_pred, zero_division=0),
                   "F1": f1_score(y_test, y_pred),
                   "ROC-AUC": roc_auc_score(y_test, y_proba),
                   "PR-AUC": average_precision_score(y_test, y_proba)})
resultats_test = pd.DataFrame(lignes).round(3)
resultats_test
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix
rf = modeles_fit["Random Forest"]
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test, display_labels=["Non réadmis", "Réadmis <30j"],
                                      cmap="Blues", values_format="d", colorbar=False, ax=ax)
ax.grid(False); ax.set_xlabel("Prédiction du modèle"); ax.set_ylabel("Réalité")
ax.set_title("Matrice de confusion — Random Forest (test)")
plt.tight_layout(); plt.show()
tn, fp, fn, tp = confusion_matrix(y_test, rf.predict(X_test)).ravel()
print(f"Recall    = {tp} / ({tp} + {fn}) = {tp / (tp + fn):.1%}  -> part des réadmis détectés")
print(f"Precision = {tp} / ({tp} + {fp}) = {tp / (tp + fp):.1%}  -> part des signalés vraiment réadmis")
print(f"Patients signalés : {tp + fp} ({(tp + fp) / len(y_test):.1%}) ; "
      f"au hasard on aurait détecté ~{(tp + fp) * y_test.mean():.0f} réadmis, le modèle en détecte {tp}")
fig, ax = plt.subplots(figsize=(7, 6))
for nom in ["Régression logistique", "Arbre de décision", "Random Forest", "HistGradientBoosting"]:
    RocCurveDisplay.from_estimator(modeles_fit[nom], X_test, y_test, name=nom, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Hasard (AUC = 0,5)")
ax.legend(); ax.set_title("Courbes ROC (test)")
plt.tight_layout(); plt.show()
proba = rf.predict_proba(X_test)[:, 1]
lignes = []
for seuil in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred = (proba >= seuil).astype(int)
    lignes.append({"Seuil": seuil,
                   "Recall": recall_score(y_test, y_pred),
                   "Precision": precision_score(y_test, y_pred),
                   "% patients signalés": y_pred.mean() * 100})
pd.DataFrame(lignes).round(3)
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve
oof = cross_val_predict(Pipeline([("prep", preprocessor), ("clf", modeles_finaux["Random Forest"])]),
                        X_train, y_train, groups=g_train, cv=cv, method="predict_proba")[:, 1]
p_, r_, seuils = precision_recall_curve(y_train, oof)
f1s = 2 * p_[:-1] * r_[:-1] / (p_[:-1] + r_[:-1] + 1e-9)
seuil_opt = seuils[np.argmax(f1s)]
print(f"Seuil qui maximise le F1 (train, hors-pli) : {seuil_opt:.3f}")
for nom, s_ in [("Seuil 0,5", 0.5), (f"Seuil optimisé ({seuil_opt:.3f})", seuil_opt)]:
    y_pred = (proba >= s_).astype(int)
    print(f"{nom:26s} recall = {recall_score(y_test, y_pred):.3f} | precision = {precision_score(y_test, y_pred):.3f} "
          f"| F1 = {f1_score(y_test, y_pred):.3f}")
from sklearn.inspection import permutation_importance
imp = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=3, random_state=42)
importances = pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=False)
top = importances.head(12)[::-1]
plt.figure(figsize=(8, 6))
plt.barh(top.index, top.values, color="steelblue")
plt.title("Importance des variables (permutation, Random Forest)")
plt.xlabel("Baisse de ROC-AUC quand la variable est mélangée")
plt.tight_layout(); plt.show()
lr = modeles_fit["Régression logistique"]
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
pd.concat([coefs.sort_values().head(6), coefs.sort_values().tail(6)]).round(3).to_frame("coefficient")
