# ============================================
# TITANIC DATA CLEANING PROJECT
# STEP 1: INITIAL DATA INSPECTION
# ============================================

import pandas as pd

# Load the original dataset
df = pd.read_csv("data/train.csv")


# 1. Display first 5 rows
print("\n===== FIRST 5 ROWS =====")
print(df.head())


# 2. Display last 5 rows
print("\n===== LAST 5 ROWS =====")
print(df.tail())


# 3. Check total rows and columns
print("\n===== DATASET SHAPE =====")
print(df.shape)


# 4. Check column names
print("\n===== COLUMN NAMES =====")
print(df.columns)


# 5. Check dataset information
print("\n===== DATASET INFORMATION =====")
df.info()


# 6. Check statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())


# 7. Check data types
print("\n===== DATA TYPES =====")
print(df.dtypes)


# 8. Check missing values
print("\n===== MISSING VALUES =====")
print(df.isnull().sum())
# ==========================================
# STEP 2: MISSING VALUES ANALYSIS
# ==========================================

# PART 1: Count missing values
missing_values = df.isnull().sum()

print("\n========== MISSING VALUES COUNT ==========")
print(missing_values)


# PART 2: Calculate missing values percentage
missing_percentage = (df.isnull().sum() / len(df)) * 100

print("\n========== MISSING VALUES PERCENTAGE ==========")
print(missing_percentage)


# PART 3: Create missing values report
missing_report = pd.DataFrame()

missing_report["Missing_Count"] = df.isnull().sum()

missing_report["Missing_Percentage"] = (
    df.isnull().sum() / len(df) * 100
)

print("\n========== MISSING VALUES REPORT ==========")
print(missing_report)


# PART 4: Display only columns with missing values
missing_only = missing_report[missing_report["Missing_Count"] > 0]

print("\n========== COLUMNS WITH MISSING VALUES ==========")
print(missing_only)


# PART 5: Sort by missing percentage
missing_sorted = missing_only.sort_values(
    by="Missing_Percentage",
    ascending=False
)

print("\n========== SORTED MISSING VALUES ==========")
print(missing_sorted)


# PART 6: Display rows with missing Age
age_missing_rows = df[df["Age"].isnull()]

print("\n========== ROWS WITH MISSING AGE ==========")
print(age_missing_rows.head(10))


# PART 7: Display rows with missing Embarked
embarked_missing_rows = df[df["Embarked"].isnull()]

print("\n========== ROWS WITH MISSING EMBARKED ==========")
print(embarked_missing_rows)


# ==========================================
# END OF STEP 2
# ==========================================
# ==========================================
# STEP 3: DUPLICATE DATA ANALYSIS & REMOVAL
# ==========================================

# PART 1: Check exact duplicate rows

duplicate_rows = df.duplicated()

print("\n========== DUPLICATE ROWS ==========")
print(duplicate_rows)


# PART 2: Count duplicate rows

duplicate_count = df.duplicated().sum()

print("\n========== TOTAL DUPLICATES ==========")
print(duplicate_count)


# PART 3: Display duplicate rows

duplicates = df[df.duplicated()]

print("\n========== DUPLICATE RECORDS ==========")
print(duplicates)


# PART 4: Check duplicate PassengerId

duplicate_ids = df["PassengerId"].duplicated().sum()

print("\n========== DUPLICATE PASSENGER IDs ==========")
print(duplicate_ids)


# Display duplicate ID records

duplicate_id_rows = df[df["PassengerId"].duplicated(keep=False)]

print("\n========== DUPLICATE ID RECORDS ==========")
print(duplicate_id_rows)


# PART 5: Create a working copy

df_clean = df.copy()

print("\n========== ORIGINAL DATASET ==========")
print(df.shape)

print("\n========== WORKING DATASET ==========")
print(df_clean.shape)


# PART 6: Remove exact duplicate rows

df_clean = df_clean.drop_duplicates()

print("\n========== AFTER REMOVING DUPLICATES ==========")
print(df_clean.shape)


# PART 7: Verify duplicate removal

duplicates_after_cleaning = df_clean.duplicated().sum()

print("\n========== DUPLICATES AFTER CLEANING ==========")
print(duplicates_after_cleaning)


# ==========================================
# END OF STEP 3
# ==========================================
# ==========================================
# STEP 4: DATA ERRORS AND INVALID VALUES
# ==========================================


# PART 1: Check invalid Age values

invalid_age = df_clean[df_clean["Age"] < 0]

print("\n========== INVALID AGE VALUES ==========")
print(invalid_age)


# PART 2: Check unusually high Age values

high_age = df_clean[df_clean["Age"] > 100]

print("\n========== AGE ABOVE 100 ==========")
print(high_age)


# PART 3: Check negative Fare values

invalid_fare = df_clean[df_clean["Fare"] < 0]

print("\n========== INVALID FARE VALUES ==========")
print(invalid_fare)


# PART 4: Check invalid Pclass values

invalid_pclass = df_clean[
    ~df_clean["Pclass"].isin([1, 2, 3])
]

print("\n========== INVALID PASSENGER CLASSES ==========")
print(invalid_pclass)


# PART 5: Check invalid Survived values

invalid_survived = df_clean[
    ~df_clean["Survived"].isin([0, 1])
]

print("\n========== INVALID SURVIVED VALUES ==========")
print(invalid_survived)


# PART 6: Check negative SibSp values

invalid_sibsp = df_clean[df_clean["SibSp"] < 0]

print("\n========== INVALID SibSp VALUES ==========")
print(invalid_sibsp)


# Check negative Parch values

invalid_parch = df_clean[df_clean["Parch"] < 0]

print("\n========== INVALID Parch VALUES ==========")
print(invalid_parch)


# PART 7: Check invalid Sex categories

invalid_sex = df_clean[
    ~df_clean["Sex"].isin(["male", "female"])
]

print("\n========== INVALID SEX VALUES ==========")
print(invalid_sex)


# PART 8: Check invalid Embarked categories

invalid_embarked = df_clean[
    df_clean["Embarked"].notnull()
    & ~df_clean["Embarked"].isin(["C", "Q", "S"])
]

print("\n========== INVALID EMBARKED VALUES ==========")
print(invalid_embarked)


# ==========================================
# END OF STEP 4
# ==========================================
# ==========================================
# STEP 5: TEXT CLEANING & STANDARDIZATION
# ==========================================

print("\n========== STEP 5: TEXT CLEANING ==========")

# Identify text columns
text_columns = ["Name", "Sex", "Ticket", "Cabin", "Embarked"]

# Inspect text values before cleaning
for column in text_columns:

    print(f"\n----- {column} -----")

    print(df_clean[column].dropna().unique()[:20])


# Remove extra spaces from text columns
for column in text_columns:

    df_clean[column] = df_clean[column].str.strip()


# Standardize category capitalization
df_clean["Sex"] = df_clean["Sex"].str.lower()

df_clean["Embarked"] = df_clean["Embarked"].str.upper()


# Verify cleaning
print("\n========== TEXT VALUES AFTER CLEANING ==========")

print("\nSex values:")
print(df_clean["Sex"].unique())

print("\nEmbarked values:")
print(df_clean["Embarked"].unique())

print("\nNames (first 10):")
print(df_clean["Name"].head(10))

print("\nMissing values in text columns:")
print(df_clean[text_columns].isnull().sum())

print("\nSTEP 5 COMPLETED!")

# ==========================================
# STEP 6: DATA TYPE CORRECTION
# ==========================================

# Part 1: Check current data types

print("\n========== CURRENT DATA TYPES ==========")

print(df_clean.dtypes)


# Part 2: Convert numeric columns

print("\n========== CONVERTING NUMERIC COLUMNS ==========")

df_clean["PassengerId"] = pd.to_numeric(
    df_clean["PassengerId"], errors="coerce"
)

df_clean["Survived"] = pd.to_numeric(
    df_clean["Survived"], errors="coerce"
)

df_clean["Pclass"] = pd.to_numeric(
    df_clean["Pclass"], errors="coerce"
)

df_clean["Age"] = pd.to_numeric(
    df_clean["Age"], errors="coerce"
)

df_clean["SibSp"] = pd.to_numeric(
    df_clean["SibSp"], errors="coerce"
)

df_clean["Parch"] = pd.to_numeric(
    df_clean["Parch"], errors="coerce"
)

df_clean["Fare"] = pd.to_numeric(
    df_clean["Fare"], errors="coerce"
)


# Part 3: Display conversion message

print("\nNumeric columns converted successfully.")


# Part 4: Check final data types

print("\n========== FINAL DATA TYPES ==========")

print(df_clean.dtypes)


# Part 5: Check dataset shape

print("\n========== FINAL DATASET SHAPE ==========")

print(df_clean.shape)


# Part 6: Check missing values after conversion

print("\n========== MISSING VALUES AFTER CONVERSION ==========")

print(df_clean.isnull().sum())


# Part 7: Final confirmation

print("\n========== STEP 6 COMPLETED ==========")

print("Data types have been checked and corrected.")

# ==========================================
# STEP 7: HANDLING MISSING VALUES
# ==========================================

# Part 1: Check missing values before cleaning

print("\n========== MISSING VALUES BEFORE CLEANING ==========")

print(df_clean.isnull().sum())


# Part 2: Fill missing Age values using median

print("\n========== FILLING MISSING AGE VALUES ==========")

age_median = df_clean["Age"].median()

print("Median Age:", age_median)

df_clean["Age"] = df_clean["Age"].fillna(age_median)

print("Missing Age values filled successfully.")


# Part 3: Fill missing Embarked values using mode

print("\n========== FILLING MISSING EMBARKED VALUES ==========")

embarked_mode = df_clean["Embarked"].mode()[0]

print("Most Frequent Embarked Value:", embarked_mode)

df_clean["Embarked"] = df_clean["Embarked"].fillna(embarked_mode)

print("Missing Embarked values filled successfully.")


# Part 4: Drop Cabin column

print("\n========== DROPPING CABIN COLUMN ==========")

df_clean = df_clean.drop(columns=["Cabin"])

print("Cabin column dropped successfully.")


# Part 5: Check missing values after cleaning

print("\n========== MISSING VALUES AFTER CLEANING ==========")

print(df_clean.isnull().sum())


# Part 6: Display dataset shape

print("\n========== DATASET SHAPE AFTER CLEANING ==========")

print(df_clean.shape)


# Part 7: Confirmation

print("\n========== STEP 7 COMPLETED ==========")

print("Missing values have been handled.")

# ==========================================
# STEP 8: FINAL DATA VALIDATION
# ==========================================

# Part 1: Check missing values

print("\n========== FINAL MISSING VALUES ==========")

print(df_clean.isnull().sum())


# Part 2: Check duplicate rows

print("\n========== FINAL DUPLICATE ROWS ==========")

print(df_clean.duplicated().sum())


# Part 3: Check data types

print("\n========== FINAL DATA TYPES ==========")

print(df_clean.dtypes)


# Part 4: Check invalid Age values

print("\n========== INVALID AGE VALUES ==========")

print(df_clean[df_clean["Age"] < 0])


# Part 5: Check invalid Fare values

print("\n========== INVALID FARE VALUES ==========")

print(df_clean[df_clean["Fare"] < 0])


# Part 6: Check invalid Survived values

print("\n========== INVALID SURVIVED VALUES ==========")

print(df_clean[~df_clean["Survived"].isin([0, 1])])


# Part 7: Check invalid Pclass values

print("\n========== INVALID PCLASS VALUES ==========")

print(df_clean[~df_clean["Pclass"].isin([1, 2, 3])])


# Part 8: Check invalid Sex values

print("\n========== INVALID SEX VALUES ==========")

print(df_clean[~df_clean["Sex"].isin(["male", "female"])])


# Part 9: Check invalid Embarked values

print("\n========== INVALID EMBARKED VALUES ==========")

print(
    df_clean[
        ~df_clean["Embarked"].isin(["C", "Q", "S"])
    ]
)


# Part 10: Final dataset shape

print("\n========== FINAL DATASET SHAPE ==========")

print(df_clean.shape)


# Part 11: Final dataset preview

print("\n========== CLEANED DATASET PREVIEW ==========")

print(df_clean.head(10))


# Part 12: Final statistical summary

print("\n========== FINAL STATISTICAL SUMMARY ==========")

print(df_clean.describe())


# Part 13: Final confirmation

print("\n========== DATA VALIDATION COMPLETED ==========")

print("Dataset validation finished successfully.")

# ==========================================
# STEP 9: SAVE CLEANED DATASET
# ==========================================

print("\n========== SAVING CLEANED DATASET ==========")

# Save cleaned dataset into output folder

df_clean.to_csv("output/cleaned_titanic.csv", index=False)

print("Cleaned dataset saved successfully!")

print("File location: output/cleaned_titanic.csv")

# ==========================================
# STEP 10: GENERATE CLEANING REPORT
# ==========================================

print("\n========== GENERATING CLEANING REPORT ==========")

# Create report file

with open("output/cleaning_report.txt", "w") as file:

    file.write("TITANIC DATA CLEANING REPORT\n")

    file.write("=" * 40 + "\n\n")

    # Original dataset information

    file.write("Original Dataset Shape:\n")
    file.write(str(df.shape) + "\n\n")

    # Cleaned dataset information

    file.write("Cleaned Dataset Shape:\n")
    file.write(str(df_clean.shape) + "\n\n")

    # Missing values

    file.write("Missing Values Remaining:\n")
    file.write(str(df_clean.isnull().sum()) + "\n\n")

    # Duplicate rows

    file.write("Duplicate Rows Remaining:\n")
    file.write(str(df_clean.duplicated().sum()) + "\n\n")

    # Column names

    file.write("Final Columns:\n")
    file.write(str(df_clean.columns.tolist()) + "\n\n")

    # Data types

    file.write("Final Data Types:\n")
    file.write(str(df_clean.dtypes) + "\n\n")


print("Cleaning report generated successfully!")

print("File location: output/cleaning_report.txt")
