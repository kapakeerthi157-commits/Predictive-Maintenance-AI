# GOOGLE COLAB WORKFLOW
# Upload the UCI AI4I 2020 CSV, or download it directly in Colab.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# Option A: upload the CSV downloaded from UCI
uploaded = files.upload()
csv_name = next(iter(uploaded))
df = pd.read_csv(csv_name)

print("Shape:", df.shape)
display(df.head())
display(df.info())
display(df.isna().sum())
display(df.describe(include="all"))

# Basic cleaning: normalise column names and remove duplicate rows.
df.columns = [str(c).strip() for c in df.columns]
df = df.drop_duplicates().copy()

required = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    "Machine failure"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Expected AI4I columns are missing: {missing}")

df["Type"] = df["Type"].astype(str).str.strip().str.upper()
for col in required[1:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=required)
df = df[df["Type"].isin(["L", "M", "H"])]
df["Machine failure"] = df["Machine failure"].astype(int)

print("Cleaned shape:", df.shape)
print("Failure class distribution:")
display(df["Machine failure"].value_counts().rename(index={0:"No failure",1:"Failure"}))

# Visualise class imbalance.
df["Machine failure"].value_counts().sort_index().plot(kind="bar", title="Machine failure class distribution")
plt.xlabel("Target (0 = no failure, 1 = failure)")
plt.ylabel("Rows")
plt.show()

# Export the cleaned dataset. Save it into the VS Code project's dataset folder.
clean_name = "ai4i2020_clean.csv"
df.to_csv(clean_name, index=False)
files.download(clean_name)
