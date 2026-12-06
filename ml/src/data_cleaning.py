
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Set project directories
SCRIPT_DIR = Path(__file__).resolve().parent
ML_DIR = SCRIPT_DIR.parent

DATA_PATH = ML_DIR / "notebooks" / "Sleep_health_and_lifestyle_dataset.csv"

OUTPUT_DIR = ML_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load original dataset
df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# 3. Remove duplicate records
df = df.drop_duplicates()

# 4. Remove unnecessary columns
columns_to_remove = [
    "Person ID",
    "Occupation",
    "Heart Rate",
    "Daily Steps",
    "Sleep Disorder"
]

df = df.drop(columns=columns_to_remove, errors="ignore")

# 5. Handle missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove rows with missing target values
df = df.dropna(subset=["Quality of Sleep"])

# Fill missing numerical values with median
numeric_columns = df.select_dtypes(include="number").columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].mode()[0])

# 6. Convert Blood Pressure into categories
def categorize_blood_pressure(bp):
    try:
        systolic, diastolic = map(int, str(bp).split("/"))

        # Simplified project categories, not a medical diagnosis
        if systolic < 90 or diastolic < 60:
            return "Low"
        elif systolic >= 130 or diastolic >= 80:
            return "High"
        else:
            return "Normal"

    except (ValueError, AttributeError):
        return "Unknown"


df["Blood Pressure"] = df["Blood Pressure"].apply(
    categorize_blood_pressure
)

# 7. Display cleaned dataset
print("\n========== CLEANED DATASET ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nBlood Pressure Categories:")
print(df["Blood Pressure"].value_counts())

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# 8. Split features and target
X = df.drop(columns=["Quality of Sleep"])
y = df["Quality of Sleep"]

# 9. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 10. Save training and testing datasets
train_df = X_train.copy()
train_df["Quality of Sleep"] = y_train

test_df = X_test.copy()
test_df["Quality of Sleep"] = y_test

train_df.to_csv(OUTPUT_DIR / "train_data.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test_data.csv", index=False)

print("\n========== SPLITTING COMPLETED ==========")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nTraining data saved successfully!")
print("Testing data saved successfully!")
