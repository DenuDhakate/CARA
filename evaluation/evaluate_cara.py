
import os
import sys
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
sys.path.insert(0, PROJECT_DIR)

from cara_backend import cara_route

BENCHMARK_DIR = os.path.join(
    os.path.dirname(__file__), "benchmark_500"
)

DATA_PATH = os.path.join(
    BENCHMARK_DIR, "cara_500_test_queries.csv"
)

OLD_RESULTS_PATH = os.path.join(
    BENCHMARK_DIR, "cara_500_benchmark_results.csv"
)

OUTPUT_PATH = os.path.join(
    BENCHMARK_DIR, "cara_500_updated_results.csv"
)

# ---------------------------------------------------------
# LOAD BENCHMARK
# ---------------------------------------------------------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Benchmark dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\n==========================================")
print("       CARA 500-QUERY EVALUATION")
print("==========================================")
print(f"Dataset: {DATA_PATH}")
print(f"Rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Find query column
query_candidates = ["query", "test_query", "question", "prompt"]
query_col = next(
    (col for col in query_candidates if col in df.columns),
    None
)

if query_col is None:
    raise ValueError(
        "Could not find query column. "
        f"Available columns: {df.columns.tolist()}"
    )

# Find expected route/label column
label_candidates = [
    "expected_route",
    "expected_model",
    "expected_small",
    "actual_small_sufficient",
    "small_sufficient",
    "label",
    "expected"
]

label_col = next(
    (col for col in label_candidates if col in df.columns),
    None
)

if label_col is None:
    raise ValueError(
        "Could not find expected route/label column. "
        "Inspect the CSV columns and update label_candidates. "
        f"Available columns: {df.columns.tolist()}"
    )

def to_expected_small(value):
    """Convert common binary/route labels to 1=SMALL, 0=MEDIUM."""
    if pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip().upper()

        if value in {"SMALL", "1", "TRUE", "YES"}:
            return 1
        if value in {"MEDIUM", "0", "FALSE", "NO"}:
            return 0

        try:
            value = float(value)
        except ValueError:
            return None

    if value in (0, 1, 0.0, 1.0):
        return int(value)

    return None

# ---------------------------------------------------------
# RUN ROUTING
# ---------------------------------------------------------

records = []

for i, row in df.iterrows():
    query = str(row[query_col])

    print(f"[{i + 1}/{len(df)}] {query[:100]}")

    try:
        decision = cara_route(query)

        expected_small = to_expected_small(row[label_col])

        records.append({
            "query": query,
            "expected_label_raw": row[label_col],
            "expected_small": expected_small,
            "route": decision["route"],
            "predicted_small": int(decision["route"] == "SMALL"),
            "local_reliability": decision["local_reliability"],
            "evidence_strength": decision["evidence_strength"],
            "familiarity": decision["familiarity"],
            "shift_penalty": decision["shift_penalty"],
            "cara_confidence": decision["cara_confidence"],
            "confidence_status": decision["confidence_status"],
            "decision_reason": decision["decision_reason"],
            "error": ""
        })

    except Exception as e:
        print(f"ERROR: {e}")
        records.append({
            "query": query,
            "expected_label_raw": row[label_col],
            "expected_small": to_expected_small(row[label_col]),
            "route": "ERROR",
            "predicted_small": None,
            "local_reliability": None,
            "evidence_strength": None,
            "familiarity": None,
            "shift_penalty": None,
            "cara_confidence": None,
            "confidence_status": "ERROR",
            "decision_reason": "",
            "error": str(e)
        })

results = pd.DataFrame(records)

# ---------------------------------------------------------
# SAVE WITHOUT OVERWRITING THE OLD BASELINE
# ---------------------------------------------------------

results.to_csv(OUTPUT_PATH, index=False)

# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

valid = results[
    results["route"].isin(["SMALL", "MEDIUM"])
].copy()

labeled = valid[valid["expected_small"].notna()].copy()

print("\n==========================================")
print("              RESULTS")
print("==========================================")
print(f"Dataset rows             : {len(df)}")
print(f"Successfully routed      : {len(valid)}")
print(f"Routing errors            : {len(df) - len(valid)}")
print(f"Rows with recognized labels: {len(labeled)}")

if len(labeled):
    y_true = labeled["expected_small"].astype(int)
    y_pred = labeled["predicted_small"].astype(int)

    accuracy = (y_true == y_pred).mean()
    print(f"\nLabel agreement           : {accuracy * 100:.2f}%")
    print(f"SMALL usage               : {(valid['route'] == 'SMALL').mean() * 100:.2f}%")
    print(f"MEDIUM usage              : {(valid['route'] == 'MEDIUM').mean() * 100:.2f}%")

    print("\nConfusion matrix")
    print("Rows = expected [MEDIUM, SMALL]")
    print("Columns = predicted [MEDIUM, SMALL]")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    print("\nClassification report")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["MEDIUM", "SMALL"],
        zero_division=0
    ))
else:
    print(
        "\nNo recognized labels were found. "
        "Do not interpret routing agreement yet."
    )
    print("Inspect the CSV columns and label values.")

print("\nResults saved to:")
print(OUTPUT_PATH)
print("\nPrevious benchmark results were not overwritten.")
print("==========================================\n")
