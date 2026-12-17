
import os
import json
import pandas as pd
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Supported dataset formats
SUPPORTED_FORMATS = {".csv", ".xlsx", ".xls", ".json"}

inventory = []

print("=" * 60)
print("CONSTRUCTION DATASET ANALYSIS")
print("=" * 60)

if not DATASET_DIR.exists():
    print(f"Dataset folder not found: {DATASET_DIR}")
    raise SystemExit(1)

files = [
    file for file in DATASET_DIR.rglob("*")
    if file.is_file() and file.suffix.lower() in SUPPORTED_FORMATS
]

if not files:
    print("No supported CSV, Excel or JSON files found.")
    raise SystemExit(0)

for file in files:
    print(f"\nProcessing: {file.name}")

    try:
        if file.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(file, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(file, encoding="latin-1")

        elif file.suffix.lower() in [".xlsx", ".xls"]:
            df = pd.read_excel(file)

        else:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            df = pd.json_normalize(data)

        rows, columns = df.shape

        missing_values = int(df.isnull().sum().sum())

        inventory.append({
            "File Name": file.name,
            "Relative Path": str(file.relative_to(DATASET_DIR)),
            "File Type": file.suffix.lower(),
            "Number of Records": rows,
            "Number of Columns": columns,
            "Column Names": ", ".join(map(str, df.columns)),
            "Missing Values": missing_values
        })

        print(f"Records: {rows}")
        print(f"Columns: {columns}")
        print(f"Missing values: {missing_values}")
        print("Column names:", list(df.columns))

    except Exception as error:
        print(f"Could not process {file.name}: {error}")

# Generate inventory report
if inventory:
    report = pd.DataFrame(inventory)

    report.to_csv(
        OUTPUT_DIR / "dataset_inventory.csv",
        index=False
    )

    total_files = len(report)
    total_records = report["Number of Records"].sum()
    total_columns = report["Number of Columns"].sum()

    summary = f"""
CONSTRUCTION DATASET SUMMARY
============================

Total files processed: {total_files}
Total records: {total_records}
Total columns across files: {total_columns}

File-wise details:
{report.to_string(index=False)}
"""

    with open(
        OUTPUT_DIR / "dataset_summary.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(summary)

    print("\n" + "=" * 60)
    print("DATASET ANALYSIS COMPLETED")
    print("=" * 60)
    print(summary)

    print("\nReports saved in:", OUTPUT_DIR)

else:
    print("\nNo files could be processed successfully.")
