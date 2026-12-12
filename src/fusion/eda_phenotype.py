
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

features = pd.read_csv(DATA_DIR / "features_phenotype.csv")
master = pd.read_csv(DATA_DIR / "master_table.csv")

data = features.merge(
    master[["subject_id", "label"]],
    on="subject_id",
    how="inner",
    validate="one_to_one"
)

data["label_name"] = data["label"].map({
    0: "Témoin",
    1: "TSA"
})

data["age_x_fiq"] = data["age"] * data["fiq"]

print("\nRépartition des classes :")
print(data["label_name"].value_counts())

print("\nStatistiques du FIQ par classe :")
print(data.groupby("label_name")["fiq"].describe())

print("\nStatistiques de Age x FIQ par classe :")
print(data.groupby("label_name")["age_x_fiq"].describe())

OUTPUT_DIR = ROOT / "reports" / "M0" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=data,
    x="label_name",
    y="fiq",
    hue="label_name"
)
plt.title("Distribution du FIQ selon la classe")
plt.xlabel("Classe")
plt.ylabel("FIQ")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fiq_by_class.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=data,
    x="label_name",
    y="age_x_fiq",
    hue="label_name"
)
plt.title("Distribution de Age x FIQ selon la classe")
plt.xlabel("Classe")
plt.ylabel("Age x FIQ")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "age_x_fiq_by_class.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=data,
    x="age",
    y="fiq",
    hue="label_name",
    alpha=0.7,
    s=55
)
plt.title("Relation entre Age et FIQ selon la classe")
plt.xlabel("Age")
plt.ylabel("FIQ")
plt.legend(title="Diagnostic")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "age_vs_fiq.png", dpi=300)
plt.show()

print("\nGraphiques enregistrés dans :", OUTPUT_DIR)
