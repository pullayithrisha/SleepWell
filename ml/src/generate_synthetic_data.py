
import pandas as pd
from pathlib import Path

from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.evaluation import evaluate_quality


# --------------------------------------------------
# 1. SET PROJECT PATHS
# --------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
ML_DIR = SCRIPT_DIR.parent

DATA_DIR = ML_DIR / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD CLEANED TRAINING AND TESTING DATA
# --------------------------------------------------

train_path = DATA_DIR / "train_data.csv"
test_path = DATA_DIR / "test_data.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("\n========== ORIGINAL DATA ==========")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Columns:", list(train_df.columns))


# --------------------------------------------------
# 3. VALIDATE DATA
# --------------------------------------------------

if "Quality of Sleep" not in train_df.columns:
    raise ValueError("Target column 'Quality of Sleep' is missing.")

if list(train_df.columns) != list(test_df.columns):
    raise ValueError("Training and testing columns do not match.")

if train_df.isnull().sum().sum() > 0:
    raise ValueError("Training data contains missing values.")

if test_df.isnull().sum().sum() > 0:
    raise ValueError("Testing data contains missing values.")


# --------------------------------------------------
# 4. CALCULATE SYNTHETIC RECORD COUNT
# --------------------------------------------------

TARGET_TOTAL = 5000

synthetic_count = TARGET_TOTAL - len(train_df) - len(test_df)

if synthetic_count <= 0:
    raise ValueError("The original dataset already has 5000 or more records.")

print("\n========== SYNTHETIC DATA PLAN ==========")
print("Original training records:", len(train_df))
print("Original testing records:", len(test_df))
print("Synthetic records to generate:", synthetic_count)
print("Expected total records:", TARGET_TOTAL)


# --------------------------------------------------
# 5. CREATE SDV METADATA
# --------------------------------------------------

metadata = Metadata.detect_from_dataframes(
    data={
        "sleep_data": train_df
    },
    infer_keys=None
)

# Quality of Sleep is the prediction target.
# Treat it as categorical for synthetic generation.
metadata.update_column(
    column_name="Quality of Sleep",
    table_name="sleep_data",
    sdtype="categorical"
)

print("\nMetadata created successfully.")


# --------------------------------------------------
# 6. TRAIN GAUSSIAN COPULA SYNTHESIZER
# --------------------------------------------------

print("\nTraining synthesizer...")

synthesizer = GaussianCopulaSynthesizer(metadata)

synthesizer.fit(
    data={
        "sleep_data": train_df
    }
)

print("Synthesizer training completed!")


# --------------------------------------------------
# 7. GENERATE SYNTHETIC DATA
# --------------------------------------------------

print("\nGenerating synthetic records...")

synthetic_result = synthesizer.sample(
    num_rows=synthetic_count
)

# SDV 2.2.0 may return a dictionary containing
# the generated table. Handle either output format.
if isinstance(synthetic_result, dict):
    synthetic_df = synthetic_result["sleep_data"]
else:
    synthetic_df = synthetic_result

print("Synthetic generation completed!")
print("Synthetic records generated:", len(synthetic_df))


# --------------------------------------------------
# 8. ROUND INTEGER COLUMNS AND LIMIT VALUES
# --------------------------------------------------

integer_columns = [
    "Age",
    "Physical Activity Level",
    "Stress Level",
    "Quality of Sleep"
]

for column in integer_columns:
    synthetic_df[column] = (
        pd.to_numeric(synthetic_df[column])
        .round()
        .clip(
            lower=train_df[column].min(),
            upper=train_df[column].max()
        )
        .astype(int)
    )


# --------------------------------------------------
# 9. CHECK SYNTHETIC DATA
# --------------------------------------------------

print("\n========== SYNTHETIC DATA PREVIEW ==========")

print(synthetic_df.head())

print("\nSynthetic data shape:", synthetic_df.shape)

print("\nMissing values:")
print(synthetic_df.isnull().sum())

print("\nSynthetic data columns:")
print(synthetic_df.columns.tolist())


# --------------------------------------------------
# 10. EVALUATE SYNTHETIC DATA QUALITY
# --------------------------------------------------

print("\nEvaluating synthetic data quality...")

quality_report = evaluate_quality(
    real_data={
        "sleep_data": train_df
    },
    synthetic_data={
        "sleep_data": synthetic_df
    },
    metadata=metadata
)

quality_score = quality_report.get_score()

print("\n========== SYNTHETIC DATA QUALITY ==========")
print("Quality Score:", round(quality_score, 4))


# --------------------------------------------------
# 11. SAVE SYNTHETIC DATA
# --------------------------------------------------

synthetic_path = DATA_DIR / "synthetic_data.csv"

synthetic_df.to_csv(
    synthetic_path,
    index=False
)

print("\nSynthetic data saved to:", synthetic_path)


# --------------------------------------------------
# 12. COMBINE ORIGINAL TRAINING + SYNTHETIC DATA
# --------------------------------------------------

augmented_train_df = pd.concat(
    [train_df, synthetic_df],
    ignore_index=True
)

augmented_path = DATA_DIR / "augmented_train_data.csv"

augmented_train_df.to_csv(
    augmented_path,
    index=False
)

print("\n========== FINAL DATASET SUMMARY ==========")

print("Original training records:", len(train_df))
print("Synthetic records:", len(synthetic_df))
print("Augmented training records:", len(augmented_train_df))
print("Original testing records:", len(test_df))

print(
    "Total records:",
    len(augmented_train_df) + len(test_df)
)

print("\nAugmented dataset saved to:", augmented_path)

print("\nSynthetic data generation completed successfully!")
