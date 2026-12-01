
# ==========================================================
# TITANIC DATA CLEANING PROJECT
# STEP 11: DATA VISUALIZATION
# UNIVARIATE, BIVARIATE AND MULTIVARIATE ANALYSIS
# ==========================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================================
# PART 1: LOAD CLEANED DATASET
# ==========================================================

df = pd.read_csv("output/cleaned_titanic.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================================
# PART 2: CREATE GRAPH FOLDERS
# ==========================================================

graph_folder = "output/graphs"

univariate_folder = os.path.join(graph_folder, "Univariate")
bivariate_folder = os.path.join(graph_folder, "Bivariate")
multivariate_folder = os.path.join(graph_folder, "Multivariate")

os.makedirs(univariate_folder, exist_ok=True)
os.makedirs(bivariate_folder, exist_ok=True)
os.makedirs(multivariate_folder, exist_ok=True)


# ==========================================================
# PART 3: GRAPH SETTINGS
# ==========================================================

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100


# ==========================================================
# PART 4: FUNCTION TO SAVE GRAPHS
# ==========================================================

def save_graph(folder, filename):

    file_path = os.path.join(folder, filename)

    plt.tight_layout()

    plt.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", file_path)


# ==========================================================
# UNIVARIATE ANALYSIS
# ANALYSIS OF ONE VARIABLE
# ==========================================================


# ----------------------------------------------------------
# GRAPH 1: SURVIVAL COUNT
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Survived"
)

plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

save_graph(
    univariate_folder,
    "01_survival_count.png"
)


# ----------------------------------------------------------
# GRAPH 2: GENDER DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Sex"
)

plt.title("Passenger Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")

save_graph(
    univariate_folder,
    "02_gender_distribution.png"
)


# ----------------------------------------------------------
# GRAPH 3: PASSENGER CLASS DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Pclass"
)

plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

save_graph(
    univariate_folder,
    "03_passenger_class.png"
)


# ----------------------------------------------------------
# GRAPH 4: AGE DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.histplot(
    data=df,
    x="Age",
    bins=30,
    kde=True
)

plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

save_graph(
    univariate_folder,
    "04_age_distribution.png"
)


# ----------------------------------------------------------
# GRAPH 5: FARE DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.histplot(
    data=df,
    x="Fare",
    bins=30,
    kde=True
)

plt.title("Passenger Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")

save_graph(
    univariate_folder,
    "05_fare_distribution.png"
)


# ----------------------------------------------------------
# GRAPH 6: EMBARKED DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Embarked"
)

plt.title("Passenger Embarkation Distribution")
plt.xlabel("Embarked Port")
plt.ylabel("Number of Passengers")

save_graph(
    univariate_folder,
    "06_embarked_distribution.png"
)


# ----------------------------------------------------------
# GRAPH 7: SIBSP DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="SibSp"
)

plt.title("Passengers with Siblings or Spouses")
plt.xlabel("Number of Siblings / Spouses")
plt.ylabel("Number of Passengers")

save_graph(
    univariate_folder,
    "07_sibsp_distribution.png"
)


# ----------------------------------------------------------
# GRAPH 8: PARCH DISTRIBUTION
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Parch"
)

plt.title("Passengers with Parents or Children")
plt.xlabel("Number of Parents / Children")
plt.ylabel("Number of Passengers")

save_graph(
    univariate_folder,
    "08_parch_distribution.png"
)


# ==========================================================
# BIVARIATE ANALYSIS
# ANALYSIS OF TWO VARIABLES
# ==========================================================


# ----------------------------------------------------------
# GRAPH 9: GENDER VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Sex",
    hue="Survived"
)

plt.title("Gender vs Survival")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")

plt.legend(
    title="Survived",
    labels=["No", "Yes"]
)

save_graph(
    bivariate_folder,
    "09_sex_vs_survival.png"
)


# ----------------------------------------------------------
# GRAPH 10: PASSENGER CLASS VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Pclass",
    hue="Survived"
)

plt.title("Passenger Class vs Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.legend(
    title="Survived",
    labels=["No", "Yes"]
)

save_graph(
    bivariate_folder,
    "10_class_vs_survival.png"
)


# ----------------------------------------------------------
# GRAPH 11: AGE VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.boxplot(
    data=df,
    x="Survived",
    y="Age"
)

plt.title("Age vs Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")

save_graph(
    bivariate_folder,
    "11_age_vs_survival.png"
)


# ----------------------------------------------------------
# GRAPH 12: FARE VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.boxplot(
    data=df,
    x="Survived",
    y="Fare"
)

plt.title("Fare vs Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Fare")

save_graph(
    bivariate_folder,
    "12_fare_vs_survival.png"
)


# ----------------------------------------------------------
# GRAPH 13: EMBARKED VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Embarked",
    hue="Survived"
)

plt.title("Embarked Port vs Survival")
plt.xlabel("Embarked Port")
plt.ylabel("Number of Passengers")

plt.legend(
    title="Survived",
    labels=["No", "Yes"]
)

save_graph(
    bivariate_folder,
    "13_embarked_vs_survival.png"
)


# ----------------------------------------------------------
# GRAPH 14: SIBSP VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="SibSp",
    hue="Survived"
)

plt.title("Siblings / Spouses vs Survival")
plt.xlabel("Number of Siblings / Spouses")
plt.ylabel("Number of Passengers")

plt.legend(
    title="Survived",
    labels=["No", "Yes"]
)

save_graph(
    bivariate_folder,
    "14_sibsp_vs_survival.png"
)


# ----------------------------------------------------------
# GRAPH 15: PARCH VS SURVIVAL
# ----------------------------------------------------------

plt.figure()

sns.countplot(
    data=df,
    x="Parch",
    hue="Survived"
)

plt.title("Parents / Children vs Survival")
plt.xlabel("Number of Parents / Children")
plt.ylabel("Number of Passengers")

plt.legend(
    title="Survived",
    labels=["No", "Yes"]
)

save_graph(
    bivariate_folder,
    "15_parch_vs_survival.png"
)


# ==========================================================
# MULTIVARIATE ANALYSIS
# ANALYSIS OF THREE OR MORE VARIABLES
# ==========================================================


# ----------------------------------------------------------
# GRAPH 16: SURVIVAL RATE BY GENDER AND CLASS
# HEATMAP
# ----------------------------------------------------------

survival_heatmap = df.pivot_table(
    values="Survived",
    index="Sex",
    columns="Pclass",
    aggfunc="mean"
)

plt.figure()

sns.heatmap(
    survival_heatmap,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu"
)

plt.title("Survival Rate by Gender and Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Gender")

save_graph(
    multivariate_folder,
    "16_sex_class_survival_heatmap.png"
)


# ----------------------------------------------------------
# GRAPH 17: CLASS, GENDER AND SURVIVAL RATE
# ----------------------------------------------------------

plt.figure()

sns.barplot(
    data=df,
    x="Pclass",
    y="Survived",
    hue="Sex",
    errorbar=None
)

plt.title("Survival Rate by Class and Gender")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")

save_graph(
    multivariate_folder,
    "17_class_sex_survival.png"
)


# ----------------------------------------------------------
# GRAPH 18: AGE, SURVIVAL AND GENDER
# ----------------------------------------------------------

plt.figure()

sns.violinplot(
    data=df,
    x="Survived",
    y="Age",
    hue="Sex",
    split=True
)

plt.title("Age Distribution by Survival and Gender")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")

save_graph(
    multivariate_folder,
    "18_age_sex_survival.png"
)


# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n==========================================")
print("DATA VISUALIZATION COMPLETED!")
print("==========================================")

print("Univariate graphs: 8")
print("Bivariate graphs: 7")
print("Multivariate graphs: 3")
print("Total graphs: 18")

print("\nGraphs saved inside:")
print("output/graphs/")

print("\nAll graphs generated successfully!")