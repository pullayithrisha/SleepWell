
import pandas as pd
from pathlib import Path

# Get project directories
SCRIPT_DIR = Path(__file__).resolve().parent
ML_DIR = SCRIPT_DIR.parent

# Dataset path (CSV is inside ml/notebooks/)
DATA_PATH = SCRIPT_DIR / "Sleep_health_and_lifestyle_dataset.csv"

# Output directory
OUTPUT_DIR = ML_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DATASET LOADED ==========")
print("Shape:", df.shape)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# 2. Display first 5 records
print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

# 3. Column names and data types
print("\n========== DATASET INFORMATION ==========")
df.info()

# 4. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 5. Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# 6. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all").T)

# 7. Check unique values
print("\n========== UNIQUE VALUES ==========")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].unique())

# 8. Save dataset summary
summary = df.describe(include="all").T
summary.to_csv(OUTPUT_DIR / "dataset_summary.csv")

# 9. Save missing-value report
df.isnull().sum().to_csv(
    OUTPUT_DIR / "missing_values.csv",
    header=["Missing Count"]
)

print("\n========== INSPECTION COMPLETED ==========")
print("Reports saved in:", OUTPUT_DIR)
