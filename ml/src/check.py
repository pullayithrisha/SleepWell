
import pandas as pd
from pathlib import Path

# Get paths
SCRIPT_DIR = Path(__file__).resolve().parent
ML_DIR = SCRIPT_DIR.parent

DATA_DIR = ML_DIR / "data" / "processed"

# Load cleaned datasets
train_df = pd.read_csv(DATA_DIR / "train_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

# Inspect training data
print("\n========== TRAINING DATA ==========")
print("Shape:", train_df.shape)
print(train_df.head(10))

print("\nColumns:")
print(train_df.columns.tolist())

print("\nMissing values:")
print(train_df.isnull().sum())

print("\nBlood pressure categories:")
print(train_df["Blood Pressure"].value_counts())

print("\nQuality of Sleep distribution:")
print(train_df["Quality of Sleep"].value_counts().sort_index())

# Inspect testing data
print("\n========== TESTING DATA ==========")
print("Shape:", test_df.shape)
print(test_df.head(5))

print("\nMissing values:")
print(test_df.isnull().sum())

print("\nInspection completed!")
