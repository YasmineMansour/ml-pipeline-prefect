#!/usr/bin/env python
# coding: utf-8

# # Prédiction de la réadmission des patients diabétiques
# ### Projet Machine Learning — Dataset *Diabetes 130-US hospitals (1999-2008)*
# 
# **Groupe :** _à compléter_ &nbsp;|&nbsp; **Date :** _à compléter_
# 
# ---
# 
# ## Sommaire
# 
# 1. Business Understanding
# 2. Data Understanding
# 3. Data Exploration
# 4. Data Preparation
# 5. Segmentation (clustering)
# 6. Classification
# 7. Évaluation et interprétation des résultats
# 8. Conclusion
# 
# > **Fichiers nécessaires** (dans le même dossier que ce notebook) : `diabetic_data.csv` et `IDS_mapping.csv`.
# > **Fichier produit** : `diabetic_data_clean.csv` (données nettoyées et préparées).

# # 1. Business Understanding
# 
# ## 1.1 Contexte
# 
# Le dataset regroupe **10 ans (1999-2008) d'hospitalisations de patients diabétiques** dans **130 hôpitaux américains**. Il a été publié par Strack et al. (2014) et est disponible sur le UCI Machine Learning Repository.
# 
# Chaque ligne correspond à **une hospitalisation** (*encounter*) d'un patient diabétique, de 1 à 14 jours. Elle décrit le patient (âge, sexe, origine), son séjour (durée, analyses, médicaments, diagnostics), son historique de soins sur l'année précédente et sa destination à la sortie.
# 
# **L'enjeu :** une **réadmission dans les 30 jours** suivant la sortie est un indicateur de qualité suivi par les hôpitaux. Elle signale souvent une sortie trop précoce, un traitement mal ajusté ou un suivi insuffisant. Elle coûte cher au système de santé et elle est en partie **évitable**.
# 
# ## 1.2 Problématiques
# 
# | Approche | Question | Utilité |
# |---|---|---|
# | **Segmentation** (non supervisée) | Quels **profils types** de patients peut-on identifier selon la lourdeur de leur séjour et leur historique de soins ? Ces profils ont-ils un risque différent ? | Définir des **parcours de suivi** adaptés à chaque profil |
# | **Classification** (supervisée) | Peut-on **prédire**, au moment de la sortie, si un patient sera réadmis dans les 30 jours ? | **Cibler** les patients à risque pour un suivi renforcé (appel, rendez-vous rapide) |
# 
# ## 1.3 Variable cible
# 
# `readmitted` prend 3 valeurs : `NO`, `>30` (réadmis après 30 jours) et `<30` (réadmis dans les 30 jours). On la transforme en **cible binaire** `readmit_30` = 1 si `<30`, 0 sinon, car c'est l'indicateur hospitalier de référence.
# 
# ## 1.4 Critères de succès
# 
# - Les classes étant **déséquilibrées** (~11 % de positifs), l'**accuracy n'est pas pertinente** : un modèle qui prédit toujours « non » obtiendrait ~89 %.
# - On privilégie le **recall** (ne pas rater de patients à risque), la **precision**, le **F1-score**, la **ROC-AUC** et la **PR-AUC**.
# - En segmentation : des groupes **interprétables** et un **score de silhouette** pour mesurer leur séparation.

# # 2. Data Understanding
# 
# ## 2.1 Imports

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import warnings
warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")


# ## 2.2 Chargement des données
# 
# Trois paramètres sont essentiels :
# 
# - **`na_values="?"`** : dans ce dataset, les valeurs manquantes sont codées `?`.
# - **`keep_default_na=False`** : par défaut, pandas transforme le texte `"None"` en valeur manquante. Or dans `A1Cresult` et `max_glu_serum`, `"None"` signifie **« test non effectué »**. C'est une information réelle, qu'on doit conserver.
# - **`low_memory=False`** : pandas lit chaque colonne en entier avant de deviner son type (évite un avertissement de type mixte sur `payer_code`).

# In[ ]:


df = pd.read_csv("diabetic_data.csv", na_values="?", keep_default_na=False, low_memory=False)
print("Dimensions :", df.shape)
df.head()


# ## 2.3 Types des variables
# 
# Le type informatique ne correspond pas toujours à la nature réelle de la variable. On classe les colonnes à la main.

# In[ ]:


print(df.dtypes.value_counts())

id_cols   = ["encounter_id", "patient_nbr"]
code_cols = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
num_cols  = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
             "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
target    = "readmitted"
cat_cols  = [c for c in df.columns if c not in id_cols + code_cols + num_cols + [target]]

print(f"\nIdentifiants : {len(id_cols)} | Codes catégoriels : {len(code_cols)} | "
      f"Numériques : {len(num_cols)} | Catégorielles : {len(cat_cols)} | Cible : 1")


# | Catégorie | Colonnes | Remarque |
# |---|---|---|
# | Identifiants | `encounter_id`, `patient_nbr` | À ne jamais donner au modèle |
# | Catégorielles codées en chiffres | `admission_type_id`, `discharge_disposition_id`, `admission_source_id` | Leur sens est donné par `IDS_mapping.csv` |
# | Numériques | durée, analyses, actes, médicaments, visites passées, nb de diagnostics | Vraies quantités |
# | Catégorielles | race, sexe, âge (tranches), spécialité, diagnostics, 23 médicaments, tests de glycémie... | |
# | Cible | `readmitted` | 3 classes |

# ## 2.4 Le dictionnaire des codes (`IDS_mapping.csv`)
# 
# Les colonnes `admission_type_id`, `discharge_disposition_id` et `admission_source_id` contiennent des **chiffres**, mais ce sont des **catégories** (1 = Emergency, 2 = Urgent...). Il n'y a aucun ordre entre ces codes.
# 
# Le fichier `IDS_mapping.csv` contient **3 tableaux empilés**, séparés par une ligne `,`. On les découpe puis on construit un dictionnaire `{code: libellé}` par colonne.

# In[ ]:


with open("IDS_mapping.csv", encoding="utf-8") as f:
    blocs = f.read().strip().split("\n,\n")

mappings = {}
for bloc in blocs:
    t = pd.read_csv(StringIO(bloc), dtype=str, keep_default_na=False)   # garde "NULL" comme texte
    col = t.columns[0]
    mappings[col] = dict(zip(t[col].astype(int), t["description"].str.strip()))

for col, m in mappings.items():
    print(f"{col} : {len(m)} codes  ->  ex. {list(m.items())[:3]}")


# In[ ]:


# Vérification : tous les codes du dataset ont un libellé
for col, m in mappings.items():
    manquants = set(df[col].unique()) - set(m.keys())
    print(f"{col:26s} codes sans libellé : {manquants if manquants else 'aucun'}")


# ## 2.5 La variable cible

# In[ ]:


print(df["readmitted"].value_counts())
print()
print((df["readmitted"].value_counts(normalize=True) * 100).round(1))


# Seulement **11,2 %** des hospitalisations sont suivies d'une réadmission à moins de 30 jours : la cible binaire sera **déséquilibrée**.

# ## 2.6 Valeurs manquantes

# In[ ]:


manquants = df.isna().mean().mul(100).round(2)
manquants[manquants > 0].sort_values(ascending=False)


# - `weight` est vide à **97 %**, `medical_specialty` à **49 %**, `payer_code` à **40 %**.
# - `race` (2,2 %) et les diagnostics (< 1,5 %) sont peu touchés.
# - `A1Cresult` et `max_glu_serum` n'ont **aucun** manquant, grâce à `keep_default_na=False`.

# ## 2.7 Doublons, patients répétés et colonnes constantes

# In[ ]:


print("Lignes dupliquées        :", df.duplicated().sum())
print("Hospitalisations uniques :", df["encounter_id"].nunique())
print("Patients uniques         :", df["patient_nbr"].nunique())

nunique = df.nunique()
print("\nColonnes constantes :", nunique[nunique == 1].index.tolist())

# Colonnes redondantes : même nom, ou même contenu (équivalent de df.T.duplicated(), sans transposer 100 000 lignes)
print("Colonnes au nom dupliqué :", df.columns[df.columns.duplicated()].tolist())
cols = df.columns.tolist()
print("Colonnes au contenu identique :",
      [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:] if df[a].equals(df[b])])


# - **Aucun doublon**, mais **71 518 patients pour 101 766 hospitalisations** : certains patients reviennent plusieurs fois. Si un même patient se retrouve dans le train **et** le test, le modèle peut le « reconnaître ». C'est une **fuite de données**, qu'on traitera en séparant les données **par patient**.
# - `examide` et `citoglipton` ont **une seule valeur**, et leur contenu est **identique** (colonnes redondantes) : elles n'apportent aucune information.

# # 3. Data Exploration
# 
# ## 3.1 Variables numériques : statistiques et distributions

# In[ ]:


stats = df[num_cols].describe().T
stats["skew"] = df[num_cols].skew()
stats["% de zéros"] = (df[num_cols] == 0).mean() * 100
stats.round(2)


# In[ ]:


fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.flatten(), num_cols):
    sns.histplot(df[col], bins=30, ax=ax, color="steelblue")
    ax.set_title(f"{col}\nskew = {df[col].skew():.2f}")
    ax.set_xlabel("")
plt.suptitle("Distribution des variables numériques", fontsize=16)
plt.tight_layout()
plt.show()


# **Observations :**
# 
# - Seule `num_lab_procedures` est à peu près symétrique.
# - `time_in_hospital` et `num_medications` ont une asymétrie à droite modérée (skew ≈ 1,1-1,3).
# - Les 3 variables d'historique (`number_outpatient`, `number_emergency`, `number_inpatient`) sont **dominées par les zéros** (67 à 89 %) et très asymétriques (skew jusqu'à 22,9).
# - **Anomalie :** `number_diagnoses` a un pic énorme à **9** (49 % des patients) et presque rien au-dessus. L'ancien système d'information **ne pouvait enregistrer que 9 diagnostics** : 9 veut souvent dire « 9 ou plus ».

# In[ ]:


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


# Les valeurs extrêmes sont nombreuses sur les variables d'historique, mais **toutes plausibles** (aucune valeur négative ou impossible). Leur traitement est discuté en partie 4.

# ## 3.2 Variables catégorielles

# In[ ]:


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


# - Population **âgée** : pic à 70-80 ans, 75 % de plus de 50 ans.
# - Sexe équilibré, mais **3 valeurs « Unknown/Invalid »** (anomalie).
# - 75 % de Caucasiens, 19 % d'Afro-Américains.

# In[ ]:


# Application du mapping pour l'exploration (copie de travail)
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


# - 53 % des admissions sont des **urgences**. 59 % des patients **rentrent chez eux**.
# - On voit des **manquants déguisés** : `NULL`, `Not Available`, `Not Mapped`, `Unknown/Invalid`.
# - La destination **« Expired »** signifie que le patient est **décédé** (codes 11, 19, 20, 21).

# In[ ]:


decedes = df["discharge_disposition_id"].isin([11, 19, 20, 21])
print("Patients décédés :", decedes.sum())
print(df.loc[decedes, "readmitted"].value_counts())


# **Anomalie critique :** les 1 652 patients décédés sont **tous** classés `NO`. Un patient décédé ne peut pas être réadmis : il ne fait pas partie de la population étudiée.

# In[ ]:


meds = df.loc[:, "metformin":"metformin-pioglitazone"].columns
usage = (df[meds] != "No").mean().mul(100).sort_values(ascending=False)

plt.figure(figsize=(10, 7))
sns.barplot(x=usage.values, y=usage.index, color="steelblue")
plt.title("% des hospitalisations où chaque médicament est prescrit")
plt.xlabel("%"); plt.ylabel("")
plt.tight_layout()
plt.show()


# L'**insuline** est prescrite dans 53 % des séjours, la **metformine** dans 20 %. **14 médicaments** sont prescrits dans moins de 2 % des cas, et certains jamais.

# In[ ]:


for col in ["medical_specialty", "diag_1", "diag_2", "diag_3", "payer_code"]:
    print(f"{col:18s} : {df[col].nunique()} catégories")
print()
print(df["A1Cresult"].value_counts())
print(df["max_glu_serum"].value_counts())


# - Les diagnostics (codes **ICD-9**) ont plus de **700 catégories** chacun : c'est une **forte cardinalité**, à regrouper.
# - Pour les tests de glycémie, `None` (test non fait) concerne 83 % et 95 % des patients : c'est une vraie catégorie.

# ## 3.3 Relations avec la cible
# 
# On crée une cible binaire temporaire. Sa moyenne dans un groupe donne directement **le taux de réadmission** de ce groupe.

# In[ ]:


df_lab["readmit_30"] = (df_lab["readmitted"] == "<30").astype(int)
moy = df_lab["readmit_30"].mean() * 100
print(f"Taux global de réadmission <30 j : {moy:.1f} %")

df_lab.groupby("readmit_30")[num_cols].mean().T.round(2)


# In[ ]:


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


# - **`number_inpatient` est le facteur le plus marqué** : le taux de réadmission passe de **8,4 %** (aucune hospitalisation passée) à **36,4 %** (5 ou plus).
# - La durée de séjour a des boxplots presque identiques : effet **faible**.

# In[ ]:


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


# - L'âge et le test A1C ont un effet **faible**.
# - **La destination de sortie compte beaucoup** : 9,3 % pour un retour à domicile, **27,7 %** pour un transfert en rééducation, 0 % pour les décédés.

# In[ ]:


plt.figure(figsize=(9, 7))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Corrélations entre variables numériques")
plt.tight_layout()
plt.show()


# Les corrélations sont **modérées** (max 0,47 entre durée de séjour et nombre de médicaments). Il n'y a **pas de redondance forte**, donc toutes les variables numériques peuvent être conservées.
# 
# ## 3.4 Synthèse des problèmes identifiés
# 
# | # | Problème | Traitement (partie 4) |
# |---|---|---|
# | 1 | 1 652 patients **décédés**, tous « non réadmis » | Suppression |
# | 2 | 3 sexes « Unknown/Invalid » | Suppression |
# | 3 | Colonnes **constantes** (examide, citoglipton) | Suppression |
# | 4 | **Manquants** : weight 97 %, specialty 49 %, payer_code 40 %, race 2 % | Suppression de colonnes / catégorie « Unknown » |
# | 5 | **Manquants déguisés** (NULL, Not Mapped...) dans les codes | Fusion en « Unknown » |
# | 6 | **Forte cardinalité** (diagnostics > 700, spécialités 72) | Regroupement métier |
# | 7 | **Asymétrie** et valeurs extrêmes sur l'historique | Transformation `log1p` |
# | 8 | `number_diagnoses` plafonné à 9 par l'ancien système | Plafonnement à 9 |
# | 9 | Patients **répétés** (risque de fuite) | Séparation train/test par patient |
# | 10 | Cible **déséquilibrée** (11 %) | `class_weight="balanced"` + métriques adaptées |

# # 4. Data Preparation
# 
# ## 4.0 Règle d'or : l'ordre des opérations
# 
# | Type d'opération | Exemple | Quand |
# |---|---|---|
# | **Règle fixe** (ne dépend pas des données) | supprimer les décédés, remplacer NaN par « Unknown », `log1p`, regrouper les diagnostics | **Avant** la séparation train/test |
# | **Règle apprise** (calculée sur les données) | moyenne/écart-type du scaler, liste des catégories du One-Hot | **Après** la séparation, apprise sur le **train uniquement** (dans un `Pipeline`) |
# 
# Calculer une règle apprise sur tout le dataset ferait « voir » le test au modèle : c'est une **fuite de données**.
# 
# Toutes les étapes 4.1 à 4.5 sont des règles fixes. L'encodage et la mise à l'échelle (4.7) sont placés dans un `Pipeline`.
# 
# **Ordre retenu :** qualité → manquants → regroupement → feature engineering (sur valeurs **brutes**) → transformations (`log1p`, plafonnement).

# In[ ]:


df = pd.read_csv("diabetic_data.csv", na_values="?", keep_default_na=False, low_memory=False)
print("Avant préparation :", df.shape)


# ## 4.1 Problèmes de qualité
# 
# | Problème | Choix | Alternative rejetée | Justification |
# |---|---|---|---|
# | Patients décédés | **Suppression** | Les garder | Ils ne peuvent pas être réadmis : ils sont **hors de la population cible**. Le modèle apprendrait une règle triviale. Les patients en soins palliatifs (*hospice*) sont **gardés** : 5,6 % ont réellement été réadmis |
# | Sexe invalide (3 lignes) | **Suppression** | Imputer « Female » | Inventer une donnée médicale pour 0,003 % des lignes n'a pas de sens |
# | examide, citoglipton | **Suppression** | — | Constantes : aucune information |

# In[ ]:


deces = [11, 19, 20, 21]
df = df[~df["discharge_disposition_id"].isin(deces)]
df = df[df["gender"] != "Unknown/Invalid"]
df = df.drop(columns=["examide", "citoglipton"])
print("Après 4.1 :", df.shape)


# ## 4.2 Valeurs manquantes
# 
# **Méthodes possibles :** supprimer la colonne, supprimer les lignes, imputer (moyenne/médiane/mode), créer une catégorie « Unknown », imputation avancée (KNN, IterativeImputer).
# 
# Avant de choisir, on vérifie si l'absence est **informative** : les patients sans valeur ont-ils un comportement différent ?

# In[ ]:


y_tmp = (df["readmitted"] == "<30")
for col in ["medical_specialty", "race", "payer_code"]:
    t = y_tmp.groupby(df[col].isna()).mean().mul(100).round(1)
    print(f"{col:18s} présente : {t[False]} %  |  manquante : {t[True]} %")


# Pour `race`, les patients sans valeur sont **nettement moins réadmis** (8,4 % contre 11,4 %) : l'absence porte une information. Imputer par le mode (Caucasian) **effacerait** cette différence.
# 
# | Variable | % manquant | Choix | Justification |
# |---|---|---|---|
# | `weight` | 97 % | **Supprimer la colonne** | Pas assez d'information pour la reconstruire : toute imputation inventerait 97 % des valeurs |
# | `payer_code` | 40 % | **Supprimer la colonne** | Assurance du patient, sans lien médical direct, taux de réadmission identique avec ou sans valeur |
# | `medical_specialty` | 49 % | **Catégorie « Unknown »** | Variable pertinente. Le mode (InternalMedicine) affecterait faussement 50 000 patients |
# | `race` | 2 % | **Catégorie « Unknown »** | L'absence est informative (8,4 % contre 11,4 %) |
# | `diag_1/2/3` | < 1,5 % | **Catégorie « Missing »** | Un diag_3 absent signifie « moins de 3 diagnostics » |
# | Codes NULL / Not Available / Not Mapped / Unknown | — | **Fusion en code 0** | 4 libellés différents pour une même réalité : « inconnu » |

# In[ ]:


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


# ## 4.3 Variables catégorielles : réduction de la cardinalité
# 
# En One-Hot, les diagnostics et la spécialité créeraient **~2 350 colonnes**, dont beaucoup quasi vides : risque de **surapprentissage**.
# 
# | Méthode | Pour | Contre |
# |---|---|---|
# | One-Hot direct | Aucune perte | 2 350 colonnes, catégories rares |
# | Top-N + « Other » | Simple | Mélange des choses sans rapport |
# | Target Encoding | 1 colonne | **Fuite de données** (utilise la cible), bruité sur les catégories rares |
# | **Regroupement métier** ✅ | Interprétable, règle fixe donc sans fuite | Perte de détail |
# 
# ### Diagnostics : chapitres officiels ICD-9 (Strack et al., 2014)

# In[ ]:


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


# ### Spécialité médicale : sens médical + Top-N
# 
# Les 13 types de chirurgie deviennent « Surgery » (le motif `"Surg"` capte aussi « Surgeon » et « SurgicalSpecialty »). Les spécialités rares rejoignent « Other ».

# In[ ]:


def groupe_specialite(s):
    if s in ["Unknown", "InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice"]:
        return s
    if s.startswith("Cardiology"):   return "Cardiology"
    if "Surg" in s:                  return "Surgery"
    if s.startswith("Orthopedics"):  return "Orthopedics"
    return "Other"

df["medical_specialty"] = df["medical_specialty"].apply(groupe_specialite)
df["medical_specialty"].value_counts()


# ### Admission et sortie : regroupement par le sens (grâce à `IDS_mapping.csv`)
# 
# Les destinations de sortie ne sont **pas toutes fusionnées** : celles qui ont un comportement distinct (Rehab 27,7 %, Hospice 5,6 %) restent séparées. Les catégories ultra-rares (< 30 patients) rejoignent « Unknown ».

# In[ ]:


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


# ## 4.4 Feature engineering
# 
# Chaque variable créée est **justifiée** puis **vérifiée**. Elles sont calculées sur les **valeurs brutes** (avant le `log1p` de l'étape 4.5).
# 
# | Variable | Justification |
# |---|---|
# | `deja_hospitalise` | Le saut le plus important est entre 0 et au moins 1 hospitalisation passée |
# | `total_visits` | Mesure globale du recours au système de soins |
# | `nb_med_changes` | Nombre de doses modifiées (Up/Down) : instabilité du traitement |
# | `nb_meds_diabete` | Nombre d'antidiabétiques prescrits : résume les médicaments rares supprimés |

# In[ ]:


df["deja_hospitalise"] = (df["number_inpatient"] > 0).astype(int)
df["total_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]

meds = df.loc[:, "metformin":"metformin-pioglitazone"].columns
df["nb_med_changes"] = df[meds].isin(["Up", "Down"]).sum(axis=1)       # AVANT de supprimer les rares
df["nb_meds_diabete"] = (df[meds] != "No").sum(axis=1)

y_tmp = (df["readmitted"] == "<30")
for col, cap in [("deja_hospitalise", None), ("total_visits", 5), ("nb_med_changes", 3), ("nb_meds_diabete", 4)]:
    s = df[col] if cap is None else df[col].clip(upper=cap)
    print(col, (y_tmp.groupby(s).mean() * 100).round(1).to_dict())


# - `deja_hospitalise` : **8,6 % → 16,9 %**, le risque double.
# - `total_visits` : tendance croissante, de 8,3 % à 23,6 %.
# - `nb_med_changes` : 10,6 % sans modification, 13,3 % avec une modification.
# - `nb_meds_diabete` : **pas de tendance claire**. On la garde comme résumé des médicaments supprimés, et on vérifiera son importance dans le modèle.
# 
# ### Réduction des médicaments : 21 → 7
# 
# On garde les médicaments prescrits dans **plus de 5 %** des séjours. En dessous, il y a trop peu de cas par modalité (Steady/Up/Down) pour apprendre quelque chose de fiable. Les compteurs ci-dessus résument l'information des médicaments supprimés.

# In[ ]:


meds_garder = ["insulin", "metformin", "glipizide", "glyburide",
               "pioglitazone", "rosiglitazone", "glimepiride"]
df = df.drop(columns=[m for m in meds if m not in meds_garder])


# ### Âge : tranche → milieu de la tranche (en années)
# 
# L'âge a un **ordre réel**. Le One-Hot le perdrait. Un encodage 0-9 serait abstrait. Le milieu de la tranche garde l'ordre **et** l'unité (années).

# In[ ]:


age_map = {f"[{10*i}-{10*(i+1)})": 10*i + 5 for i in range(10)}
df["age"] = df["age"].map(age_map)
df["age"].value_counts().sort_index()


# ### Variable cible
# 
# Le binaire « < 30 jours » est l'indicateur hospitalier de référence, et une réadmission rapide est liée à la prise en charge. `readmitted` est ensuite **supprimée** : la garder serait la fuite de données la plus grave possible.

# In[ ]:


df["readmit_30"] = (df["readmitted"] == "<30").astype(int)
df = df.drop(columns=["readmitted"])
print(f"Taux de réadmission <30 j : {df['readmit_30'].mean() * 100:.2f} %")


# ## 4.5 Valeurs extrêmes et transformations
# 
# **1. Aucune valeur impossible** (pas de valeur négative, plages plausibles). Les « outliers » sont des valeurs **rares mais réelles**.
# 
# **2. Que coûterait leur suppression ?**

# In[ ]:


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


# Supprimer les outliers ferait perdre **34 % des données**, et **en priorité les patients à risque** (14,5 % de réadmission contre 9,7 %). On **les garde**.
# 
# | Méthode | Décision | Raison |
# |---|---|---|
# | Suppression | ❌ | -34 % de données, perte des patients à risque |
# | Plafonnement (percentile) | ❌ | Écrase la différence entre 6 et 76 urgences ; le seuil est appris sur les données |
# | **`log1p` (log(1 + x))** | ✅ | Garde toutes les lignes et l'ordre, compresse les extrêmes, **formule fixe** (pas de fuite), gère les zéros (log(1) = 0) |
# | RobustScaler | ❌ | IQR = 0 sur les variables à 75 % de zéros : aucun effet |
# 
# On applique `log1p` aux 3 variables d'historique et à `total_visits`.
# 
# **Cas particulier :** `number_diagnoses` est **plafonné à 9** pour aligner tous les patients sur la limite de l'ancien système (seulement 111 lignes concernées). Ici, le seuil n'est pas arbitraire : il correspond à une **limite réelle de collecte**.

# In[ ]:


df["number_diagnoses"] = df["number_diagnoses"].clip(upper=9)

hist_cols = ["number_outpatient", "number_emergency", "number_inpatient", "total_visits"]
for col in hist_cols:
    avant = df[col].skew()
    df[col] = np.log1p(df[col])
    print(f"{col:18s} skew avant = {avant:6.2f}   après = {df[col].skew():5.2f}")


# L'asymétrie est fortement réduite, mais pas éliminée : aucune transformation ne peut étaler une variable à 85 % de zéros. C'est pourquoi on a créé la variable binaire `deja_hospitalise`.

# ## 4.6 Export du fichier de données nettoyées et préparées
# 
# Le fichier contient toutes les transformations **fixes** (4.1 à 4.5). L'encodage One-Hot et la standardisation ne sont **pas** appliqués dans le fichier : ce sont des règles **apprises**, qui doivent être calculées sur le train uniquement (étape 4.7). C'est le choix méthodologique qui évite la fuite de données.

# In[ ]:


print("Dimensions finales :", df.shape)
print("Valeurs manquantes :", df.isna().sum().sum())
df.to_csv("diabetic_data_clean.csv", index=False)
print("Fichier enregistré : diabetic_data_clean.csv")
df.head()


# ## 4.7 Encodage et mise à l'échelle (`ColumnTransformer`)
# 
# **Encodage des catégorielles : One-Hot** ✅
# 
# - Le **Label Encoding** inventerait un ordre (« Urgent = 3 > Emergency = 1 ») qui n'existe pas.
# - `A1Cresult` et les médicaments ne sont **pas ordinaux** : « None » (test non fait) et « Up/Down » n'ont pas de place dans un ordre.
# - `drop="if_binary"` : une seule colonne pour les variables à 2 catégories (évite la redondance et la multicolinéarité).
# - `handle_unknown="ignore"` : une catégorie absente du train ne fait pas planter le modèle.
# 
# **Mise à l'échelle : StandardScaler** ✅
# 
# | Scaler | Décision | Raison |
# |---|---|---|
# | MinMaxScaler | ❌ | Dépend du min et du max : écrasé par les valeurs extrêmes |
# | RobustScaler | ❌ | IQR = 0 pour `number_outpatient` et `number_emergency` : aucun effet |
# | **StandardScaler** | ✅ | Extrêmes déjà atténués par `log1p` ; attendu par la régression logistique et les modèles à distance |
# 
# **Pourquoi un `ColumnTransformer` plutôt que `pd.get_dummies` ?** Il garantit que les règles sont apprises **sur le train seulement** (`fit`) puis appliquées au test (`transform`), y compris dans chaque pli de validation croisée.

# In[ ]:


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


# ## 4.8 Séparation train/test et déséquilibre des classes
# 
# ### Séparation par patient et stratifiée
# 
# | Méthode | Problème |
# |---|---|
# | `train_test_split` simple | Un même patient dans le train **et** le test (fuite) |
# | Garder 1 séjour par patient | Perte de 30 % des données |
# | **`StratifiedGroupKFold`** ✅ | Patients non coupés **et** 11 % de positifs des deux côtés |
# 
# On mesure d'abord la fuite qu'aurait provoquée une séparation simple :

# In[ ]:


from sklearn.model_selection import train_test_split, StratifiedGroupKFold

X = df.drop(columns=["readmit_30", "encounter_id", "patient_nbr"])
y = df["readmit_30"]
groups = df["patient_nbr"]

X_a, X_b, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
communs = set(groups.loc[X_a.index]) & set(groups.loc[X_b.index])
print(f"Split simple : {groups.loc[X_b.index].isin(communs).sum()} lignes du test sur {len(X_b)} "
      f"appartiennent à des patients déjà vus dans le train")


# In[ ]:


sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
g_train = groups.iloc[train_idx]

print(f"Train : {len(X_train)} | Test : {len(X_test)}")
print(f"% réadmis — train : {y_train.mean() * 100:.2f} % | test : {y_test.mean() * 100:.2f} %")
print("Patients communs :", len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])))


# ### Déséquilibre des classes
# 
# | Méthode | Pour | Contre |
# |---|---|---|
# | Ne rien faire | — | Le modèle prédit toujours « non » (recall ≈ 0) |
# | Sous-échantillonnage | Rapide | Jette ~70 000 lignes du train |
# | SMOTE | Pas de perte | Crée des patients **synthétiques** ; sur des colonnes One-Hot, les valeurs interpolées n'ont pas de sens |
# | **`class_weight="balanced"`** ✅ | Aucune donnée supprimée ni inventée | Indisponible pour certains modèles (KNN) |
# 
# Comparaison avec la même régression logistique :

# In[ ]:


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

# Comparaison optionnelle (nécessite : pip install imbalanced-learn)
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


# - **Sans correction, le modèle est inutile** : il détecte moins de 1 % des réadmis, malgré 88,6 % d'accuracy.
# - Les méthodes de correction font monter le recall à environ **53 %**. L'accuracy baisse, ce qui est attendu.
# - `class_weight="balanced"` obtient les **meilleurs résultats** (à égalité avec le sous-échantillonnage, devant SMOTE), **sans perdre ni inventer de données**. C'est notre choix.

# ## 4.9 Réduction de dimension : Analyse en Composantes Principales (ACP)
# 
# L'ACP résume les variables numériques en **composantes** non corrélées, classées par part d'information (variance) expliquée. On l'utilise ici pour **comprendre la structure** des variables numériques et **détecter des redondances**. Les données sont standardisées avant l'ACP, sinon les variables à grande échelle domineraient.

# In[ ]:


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


# In[ ]:


fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Éboulis des valeurs propres (scree plot)
axes[0].bar(acp.index, acp["valeur propre"], color="steelblue")
axes[0].axhline(1, color="red", linestyle="--", label="Kaiser (= 1)")
axes[0].set_title("Éboulis des valeurs propres"); axes[0].legend()
axes[0].tick_params(axis="x", rotation=45)

# Cercle des corrélations (PC1, PC2)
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


# **Interprétation :**
# 
# - **PC1** est surtout portée par l'**historique de soins** (`total_visits`, `number_inpatient`, `number_outpatient`, `number_emergency`), avec une contribution du séjour. **PC2** oppose la **lourdeur du séjour** (durée, médicaments, actes, analyses : côté positif) à l'historique (côté négatif). Ce sont exactement les deux dimensions qu'on retrouvera en segmentation.
# - Le critère de Kaiser retient **4 composantes** (la 5e est juste à la limite, 0,999), et il en faut **8 sur 12** pour atteindre 80 % de la variance : l'information est **répartie** sur de nombreuses variables, peu corrélées entre elles.
# - **La dernière composante a une valeur propre quasi nulle (0,025)** : une variable est presque une combinaison exacte des autres. Cette composante ne mélange que `total_visits` et les trois variables d'historique : `total_visits` en est la somme (à un `log1p` près). On le savait par construction ; l'ACP le confirme.
# 
# **Pourquoi ne pas utiliser l'ACP comme entrée des modèles ?** Elle ne porte que sur les 12 variables numériques (les 100 colonnes One-Hot n'en font pas partie), elle ne réduirait la dimension que de 12 à 8 colonnes, et elle ferait **perdre l'interprétabilité** (« PC3 » n'a pas de sens pour un médecin). La redondance de `total_visits` est gérée plus loin : on l'exclut du clustering, et la sélection de variables (6.3) vérifie son utilité en classification.

# # 5. Segmentation (clustering)
# 
# ## 5.1 Problématique et choix des variables
# 
# > Peut-on identifier des **profils types** de patients selon la **lourdeur de leur séjour** et leur **historique de soins** ? Ces profils ont-ils un risque de réadmission différent ?
# 
# - La cible `readmit_30` **n'est pas utilisée** pour construire les clusters. Elle sert seulement **après**, pour interpréter.
# - On utilise **10 variables numériques** décrivant le séjour et l'historique. Les variables One-Hot domineraient la distance et brouilleraient les groupes.
# - `total_visits` et `deja_hospitalise` sont exclues : elles dérivent des variables d'historique déjà présentes et leur donneraient un poids double.
# - **Standardisation obligatoire** : K-Means repose sur des distances. En clustering, il n'y a pas de train/test, donc pas de risque de fuite.

# In[ ]:


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering

clust_features = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                  "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                  "nb_med_changes"]
X_clust = StandardScaler().fit_transform(df[clust_features])


# ## 5.2 Choix de la méthode
# 
# | Méthode | Décision | Raison |
# |---|---|---|
# | **K-Means** | ✅ | Rapide sur 100 000 patients, centres directement interprétables |
# | CAH | ❌ (sur tout le dataset) | 5 milliards de distances à calculer (~40 Go de mémoire). Utilisée en 5.4 sur un **échantillon**, pour vérifier la stabilité de K-Means |
# | DBSCAN | ❌ | Variables entières (beaucoup de valeurs identiques) : notion de densité faussée |
# | GMM | ❌ | Plus lent, suppose des distributions en cloche (nos variables sont asymétriques) |
# 
# ## 5.3 Choix du nombre de clusters

# In[ ]:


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


# **Choix : k = 3.** C'est le meilleur score de silhouette, qui **chute nettement** à k = 4. La courbe d'inertie n'a pas de coude net. L'indice de **Davies-Bouldin** (rapport entre la dispersion dans les groupes et la distance entre groupes) baisse fortement de k = 2 à k = 3, puis continue de baisser lentement : il ne donne pas d'optimum clair, ce qui est fréquent quand les données forment un continuum. La silhouette tranche donc pour k = 3. k = 2 serait trop grossier pour définir des parcours de soins.
# 
# **Interprétation honnête :** une silhouette de **0,16 est faible**. Les patients forment un **continuum** plutôt que des groupes bien séparés. La segmentation est une **simplification utile**, pas la découverte de groupes naturels.
# 
# ## 5.4 Modèle final et profils

# In[ ]:


kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
df["cluster"] = kmeans.fit_predict(X_clust)

centres = pd.DataFrame(kmeans.cluster_centers_, columns=clust_features)
plt.figure(figsize=(12, 3.5))
sns.heatmap(centres, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Centres des clusters (valeurs standardisées : 0 = moyenne)")
plt.ylabel("Cluster")
plt.tight_layout()
plt.show()


# In[ ]:


# Profil en unités réelles (on annule le log1p des variables d'historique pour la lecture)
profil = df[clust_features + ["readmit_30"]].copy()
for col in ["number_outpatient", "number_emergency", "number_inpatient"]:
    profil[col] = np.expm1(profil[col])
profil["cluster"] = df["cluster"]

tab = profil.groupby("cluster").mean()
tab["readmit_30"] = tab["readmit_30"] * 100
tab = tab.round(2)
tab["taille (%)"] = (df["cluster"].value_counts(normalize=True).sort_index() * 100).round(1)
tab.rename(columns={"readmit_30": "% réadmis <30 j"}).T


# | Cluster | Nom | Description | % réadmis |
# |---|---|---|---|
# | **0** (56 %) | **Séjour léger** | Séjour court (3 j), peu d'analyses et de médicaments, peu d'antécédents | **9,2 %** |
# | **1** (30 %) | **Séjour lourd** | Séjour long (7 j), 2× plus de médicaments et d'analyses, peu d'antécédents | **12,8 %** |
# | **2** (14 %) | **Recours fréquent** | Séjour moyen, mais consultations, urgences et hospitalisations répétées dans l'année | **16,9 %** |
# 
# ### Stabilité : comparaison avec une CAH (Ward) sur un échantillon
# 
# La CAH est impossible sur 100 000 patients, mais on peut la lancer sur **5 000 patients** tirés au hasard et comparer ses groupes à ceux de K-Means avec l'**indice de Rand ajusté (ARI)** : 1 = partitions identiques, 0 = accord dû au hasard.

# In[ ]:


ech = np.random.RandomState(1).choice(len(X_clust), 5000, replace=False)
cah = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_clust[ech])
print("ARI K-Means vs CAH (Ward), 5 000 patients :", round(adjusted_rand_score(df["cluster"].values[ech], cah), 3))


# L'ARI est d'environ **0,33** : les deux méthodes s'accordent **partiellement**. C'est cohérent avec la silhouette faible : quand les données forment un continuum, deux algorithmes ne placent pas les frontières exactement au même endroit. Les **profils** restent valables pour décrire la population, mais l'affectation d'un patient précis à un cluster n'est pas une vérité absolue.
# 
# ## 5.5 Visualisation (ACP)
# 
# L'ACP résume les 10 variables en 2 axes, **uniquement pour dessiner** les clusters.

# In[ ]:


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


# **Interprétation de la segmentation :**
# 
# - **3 profils interprétables**, avec un risque de réadmission qui va **de 9,2 % à 16,9 %**, alors que la cible n'a pas été utilisée pour les construire. La segmentation capte un phénomène **réel**.
# - **Usage pratique :** appel de suivi systématique pour le profil « recours fréquent », vérification du traitement pour le profil « séjour lourd ».
# - **Limite :** les groupes se chevauchent (silhouette 0,16, et l'ACP ne garde que 36 % de l'information).

# # 6. Classification
# 
# ## 6.1 Problématique et modèles
# 
# > Prédire, au moment de la sortie, si un patient sera réadmis dans les 30 jours (`readmit_30`).
# 
# | Modèle | Rôle |
# |---|---|
# | **Dummy** | Référence : prédit toujours la classe majoritaire |
# | **Régression logistique** | Simple, interprétable (coefficients) |
# | **Arbre de décision** | Très lisible, capte les interactions |
# | **Random Forest** | Vote de 200 arbres, généralement plus robuste |
# | **HistGradientBoosting** | Arbres construits **l'un après l'autre**, chacun corrigeant les erreurs du précédent ; souvent le plus performant sur données tabulaires |
# | **KNN** | Modèle classique, sert de comparaison |
# 
# **Écartés :** le **SVM** (temps de calcul trop élevé sur 80 000 patients) et le **Naive Bayes** (suppose des variables indépendantes, faux ici).
# 
# Le **test reste « sous scellés »** : comparaisons et réglages se font par **validation croisée sur le train** (groupée par patient, 5 plis). Le Pipeline complet est réentraîné à chaque pli : aucune fuite.
# 
# ## 6.2 Comparaison des modèles (validation croisée)

# In[ ]:


from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# La colonne "cluster" n'est pas utilisée pour la classification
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


# - **KNN échoue** (recall ≈ 0) : sans `class_weight`, la majorité de ses voisins sont « non réadmis ». Il est écarté.
# - **L'arbre** est **instable** (écart-type du recall le plus élevé).
# - **Random Forest**, **HistGradientBoosting** et **régression logistique** sont très proches (AUC 0,665 à 0,671, écarts du même ordre que les écarts-types). La forêt a la meilleure AUC, le boosting le meilleur recall.
# 
# ## 6.3 Sélection de variables : méthodes *Filter* et *Wrapper*
# 
# **Filter (χ²)** : un score statistique mesure le lien entre chaque variable et la cible, **indépendamment du modèle**. Le χ² exige des valeurs positives : on l'applique aux variables encodées **sans standardisation** (elles sont toutes ≥ 0), et uniquement sur le **train**.

# In[ ]:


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


# Le χ² place en tête l'**historique d'hospitalisation** (`number_inpatient`, `total_visits`, `deja_hospitalise`) puis la **destination de sortie** (Rehab, Home) : c'est cohérent avec l'exploration. Limite : le χ² juge chaque variable **seule**, sans voir leurs redondances.
# 
# **Wrapper (RFE)** : on entraîne une régression logistique, on retire les variables les moins utiles, et on recommence jusqu'à en garder 30. Pour rester sans fuite, la RFE est placée **dans le Pipeline** et évaluée en validation croisée groupée.

# In[ ]:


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


# Réduire à 30 variables fait **légèrement baisser** l'AUC (environ 0,665 → 0,658). Les variables retirées portent un peu d'information, et le nombre de colonnes (112) reste raisonnable pour 80 000 patients grâce aux regroupements de la partie 4. **On garde donc toutes les variables.** Le Random Forest et le boosting font de toute façon leur propre sélection en choisissant les variables les plus utiles à chaque découpage.
# 
# ## 6.4 Réglage des hyperparamètres
# 
# ### Arbre de décision : le surapprentissage

# In[ ]:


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


# Plus l'arbre est profond, plus il **colle au train** (AUC → 1,0 sans limite) et plus il **généralise mal** (AUC validation → 0,52). C'est le **surapprentissage**.
# 
# **Choix : `max_depth=4`** : même score de validation que 6, mais plus simple et avec moins d'écart train/validation (**principe de parcimonie**). Un arbre de profondeur 4 peut en plus être dessiné et expliqué.
# 
# ### Random Forest : `GridSearchCV`

# In[ ]:


pipe_rf = Pipeline([("prep", preprocessor),
                    ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                   n_jobs=-1, random_state=42))])
grille = {"clf__min_samples_leaf": [5, 20, 50],
          "clf__max_features": ["sqrt", 0.3]}

gs = GridSearchCV(pipe_rf, grille, scoring="roc_auc", cv=cv3)
gs.fit(X_train, y_train, groups=g_train)

print("Meilleurs paramètres :", gs.best_params_, "| AUC :", round(gs.best_score_, 4))
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score"]].sort_values("mean_test_score", ascending=False)


# Toutes les combinaisons donnent une AUC entre 0,66 et 0,67 : le Random Forest est **peu sensible** à ces réglages. **La limite vient des données**, pas des hyperparamètres.

# # 7. Évaluation et interprétation des résultats
# 
# ## 7.1 Évaluation finale sur le jeu de test (utilisé une seule fois)

# In[ ]:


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


# - Les scores du test sont **proches de ceux de la validation croisée** : le modèle généralise comme prévu.
# - **Random Forest et HistGradientBoosting sont à égalité** (AUC 0,660 tous les deux). Le boosting a un meilleur recall et une PR-AUC légèrement supérieure, la forêt une meilleure precision. Les écarts sont plus petits que la variabilité observée en validation croisée : **les deux modèles se valent**.
# - **Modèle retenu : Random Forest**, le meilleur en validation croisée (étape de sélection, sans toucher au test). La régression logistique est un très bon second choix, plus simple à expliquer.
# - La **PR-AUC** a pour référence la proportion de positifs (0,113, comme le Dummy) : la forêt fait presque **2 fois mieux que le hasard**.
# 
# ## 7.2 Matrice de confusion

# In[ ]:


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


# Le modèle détecte **environ 1 patient réadmis sur 2**. Parmi les patients signalés, environ 1 sur 5,4 est un vrai réadmis. Comparé à un ciblage au hasard du même nombre de patients, il **multiplie par 1,6** le nombre de réadmissions repérées.
# 
# ## 7.3 Courbes ROC

# In[ ]:


fig, ax = plt.subplots(figsize=(7, 6))
for nom in ["Régression logistique", "Arbre de décision", "Random Forest", "HistGradientBoosting"]:
    RocCurveDisplay.from_estimator(modeles_fit[nom], X_test, y_test, name=nom, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Hasard (AUC = 0,5)")
ax.legend(); ax.set_title("Courbes ROC (test)")
plt.tight_layout(); plt.show()


# Avec une AUC de 0,66, si l'on prend un patient réadmis et un non réadmis au hasard, le modèle donne un risque plus élevé au réadmis **2 fois sur 3**. Forêt, boosting et régression logistique sont presque superposés.
# 
# ## 7.4 Choix du seuil de décision

# In[ ]:


proba = rf.predict_proba(X_test)[:, 1]
lignes = []
for seuil in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred = (proba >= seuil).astype(int)
    lignes.append({"Seuil": seuil,
                   "Recall": recall_score(y_test, y_pred),
                   "Precision": precision_score(y_test, y_pred),
                   "% patients signalés": y_pred.mean() * 100})
pd.DataFrame(lignes).round(3)


# Le seuil règle le **compromis recall / precision**. Un seuil bas détecte presque tous les réadmis mais signale presque tout le monde. Un seuil haut est plus précis mais rate la plupart des réadmis.
# 
# ### Seuil optimisé sur le train (sans toucher au test)
# 
# Pour choisir un seuil de façon objective, on calcule des **prédictions hors-pli** (*out-of-fold*) sur le train : chaque patient est prédit par un modèle qui ne l'a pas vu. On retient le seuil qui **maximise le F1** sur ces prédictions, puis on l'applique au test.

# In[ ]:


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


# Le seuil qui maximise le F1 est **très proche de 0,5**, et les résultats sur le test sont quasi identiques. Le seuil par défaut est donc déjà un bon compromis ici, grâce à `class_weight="balanced"` qui recentre les probabilités. Si l'hôpital préfère détecter plus de patients (ou en signaler moins), **le choix du seuil reste une décision métier**, selon ses ressources de suivi.
# 
# ## 7.5 Importance des variables

# In[ ]:


from sklearn.inspection import permutation_importance

imp = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=3, random_state=42)
importances = pd.Series(imp.importances_mean, index=X_test.columns).sort_values(ascending=False)

top = importances.head(12)[::-1]
plt.figure(figsize=(8, 6))
plt.barh(top.index, top.values, color="steelblue")
plt.title("Importance des variables (permutation, Random Forest)")
plt.xlabel("Baisse de ROC-AUC quand la variable est mélangée")
plt.tight_layout(); plt.show()


# L'importance par permutation mesure la **baisse de performance** quand on mélange une variable. Elle travaille sur les 33 variables d'origine (et non sur les 112 colonnes One-Hot), et elle est mesurée sur le test.
# 
# - **`discharge_disposition`** domine largement : la destination de sortie est le facteur n°1.
# - **L'historique d'hospitalisation** (`number_inpatient`, `deja_hospitalise`) suit. C'est cohérent avec l'exploration **et** la segmentation.
# - Deux variables créées (`deja_hospitalise`, `total_visits`) sont dans le top 5 : le **feature engineering a été utile**.

# In[ ]:


lr = modeles_fit["Régression logistique"]
coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
pd.concat([coefs.sort_values().head(6), coefs.sort_values().tail(6)]).round(3).to_frame("coefficient")


# Les coefficients de la régression logistique donnent le **sens** de l'effet : une sortie en **rééducation** augmente fortement le risque, une sortie en **soins palliatifs** ou **à domicile** le diminue. Les coefficients de variables corrélées (`number_inpatient` / `deja_hospitalise`) doivent être lus **ensemble**.
# 
# ## 7.6 Synthèse et limites
# 
# | | Segmentation | Classification |
# |---|---|---|
# | Méthode | K-Means, k = 3 (silhouette, Davies-Bouldin, ARI avec la CAH) | Random Forest (à égalité avec HistGradientBoosting, + régression logistique) |
# | Résultat principal | 3 profils : risque de 9,2 % à 16,9 % | ROC-AUC 0,66, recall ~51 %, PR-AUC ~0,21 |
# | Facteur clé | Historique de soins | Destination de sortie, historique d'hospitalisation |
# | Limite | Silhouette faible (0,16), accord partiel avec la CAH (ARI ≈ 0,33) : continuum | Signal faible : plafond ~0,66 quel que soit le modèle, le jeu de variables ou le seuil |
# 
# **Pourquoi le score plafonne :** tous les modèles et tous les réglages atteignent le même plafond. La réadmission dépend de facteurs **absents du dataset** : situation sociale, entourage, observance du traitement, résultats biologiques détaillés. Les études publiées sur ce dataset obtiennent des AUC du même ordre (~0,65-0,70).
# 
# **Pistes d'amélioration :** réglage plus poussé du boosting (XGBoost, LightGBM), ajout du cluster comme variable, seuil fixé selon un coût défini avec l'hôpital (faux négatif contre faux positif), K-Prototypes pour inclure les variables catégorielles dans la segmentation.

# # 8. Conclusion
# 
# 1. **Exploration :** population âgée, cible déséquilibrée (11 %), signal porté surtout par l'**historique d'hospitalisation** et la **destination de sortie**. 10 problèmes de qualité ont été identifiés.
# 2. **Préparation :** chaque choix est justifié face à ses alternatives (catégorie « Unknown » plutôt que mode, `log1p` plutôt que suppression, regroupement ICD-9 plutôt que Target Encoding, StandardScaler plutôt que Robust, séparation par patient, `class_weight`). Les transformations apprises sont isolées dans un `Pipeline` pour éviter toute fuite. L'ACP confirme deux dimensions principales (lourdeur du séjour, historique de soins) et la redondance de `total_visits`.
# 3. **Segmentation :** 3 profils (séjour léger, séjour lourd, recours fréquent), avec un risque qui double du premier au troisième. Les profils sont utiles pour décrire, mais les frontières restent floues (continuum).
# 4. **Classification :** 5 modèles comparés en validation croisée groupée ; la sélection de variables (χ², RFE) n'améliore pas le score. Le Random Forest repère environ 1 réadmission sur 2 et cible 1,6 fois mieux que le hasard. Il est utile comme **outil d'aide au ciblage**, pas comme diagnostic.
