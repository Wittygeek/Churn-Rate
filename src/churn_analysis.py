from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

RANDOM_STATE = 42


@dataclass
class ExperimentArtifacts:
    metrics: List[Tuple[str, float]]
    top_coefficients: List[Tuple[str, float]]
    confusion_matrix: List[List[int]]


def generate_customer_data(n_samples: int = 3000, seed: int = RANDOM_STATE) -> List[Dict[str, object]]:
    random.seed(seed)
    records: List[Dict[str, object]] = []

    contracts = ["Month-to-month", "One year", "Two year"]
    services = ["DSL", "Fiber optic", "No"]
    payments = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]

    for i in range(1, n_samples + 1):
        contract = random.choices(contracts, weights=[58, 23, 19], k=1)[0]
        service = random.choices(services, weights=[35, 50, 15], k=1)[0]
        payment = random.choices(payments, weights=[34, 18, 24, 24], k=1)[0]
        tenure = max(0, min(72, int(random.gauss(28, 19))))
        monthly = round(max(18.0, min(130.0, random.gauss(74, 28))), 2)
        support_tickets = max(0, min(12, int(random.expovariate(1 / 1.8))))
        age = max(18, min(86, int(random.gauss(42, 13))))
        senior = 1 if age >= 65 else 0
        partner = random.choice(["Yes", "No"])
        dependents = random.choices(["Yes", "No"], weights=[31, 69], k=1)[0]
        security = random.choices(["Yes", "No"], weights=[36, 64], k=1)[0]

        logit = (
            -1.1
            + (1.4 if contract == "Month-to-month" else 0)
            + (-1.2 if contract == "Two year" else 0)
            + (0.9 if service == "Fiber optic" else 0)
            + (0.65 if payment == "Electronic check" else 0)
            + 0.03 * (monthly - 70)
            - 0.04 * tenure
            + 0.27 * support_tickets
            + 0.22 * senior
            + (0.4 if security == "No" else 0)
            + random.gauss(0, 0.7)
        )
        prob = 1 / (1 + math.exp(-logit))
        churn = 1 if random.random() < prob else 0

        records.append(
            {
                "customer_id": f"CUST-{i:05d}",
                "age": age,
                "senior_citizen": senior,
                "partner": partner,
                "dependents": dependents,
                "tenure_months": tenure,
                "contract_type": contract,
                "internet_service": service,
                "online_security": security,
                "payment_method": payment,
                "support_tickets": support_tickets,
                "monthly_charges": monthly,
                "churn": churn,
            }
        )
    return records


def build_feature_space(rows: Sequence[Dict[str, object]]) -> Tuple[List[str], Dict[str, List[str]]]:
    categorical = ["partner", "dependents", "contract_type", "internet_service", "online_security", "payment_method"]
    numeric = ["age", "senior_citizen", "tenure_months", "support_tickets", "monthly_charges"]

    cat_values: Dict[str, List[str]] = {}
    for c in categorical:
        cat_values[c] = sorted({str(r[c]) for r in rows})

    feature_names = numeric[:]
    for c in categorical:
        for v in cat_values[c]:
            feature_names.append(f"{c}={v}")
    return feature_names, cat_values


def vectorize(rows: Sequence[Dict[str, object]], feature_names: List[str], cat_values: Dict[str, List[str]]) -> Tuple[List[List[float]], List[int]]:
    X: List[List[float]] = []
    y: List[int] = []
    numeric = ["age", "senior_citizen", "tenure_months", "support_tickets", "monthly_charges"]

    for r in rows:
        vec: List[float] = [float(r[n]) for n in numeric]
        for c in ["partner", "dependents", "contract_type", "internet_service", "online_security", "payment_method"]:
            for v in cat_values[c]:
                vec.append(1.0 if str(r[c]) == v else 0.0)
        X.append(vec)
        y.append(int(r["churn"]))

    # standardize numeric cols only
    for j in range(len(numeric)):
        col = [row[j] for row in X]
        mean = sum(col) / len(col)
        var = sum((v - mean) ** 2 for v in col) / len(col)
        std = math.sqrt(var) or 1.0
        for i in range(len(X)):
            X[i][j] = (X[i][j] - mean) / std
    return X, y


def train_logistic_regression(X: List[List[float]], y: List[int], lr: float = 0.08, epochs: int = 450) -> List[float]:
    n = len(X)
    m = len(X[0])
    w = [0.0] * (m + 1)  # bias at index 0

    for _ in range(epochs):
        grad = [0.0] * (m + 1)
        for xi, yi in zip(X, y):
            z = w[0] + sum(w[j + 1] * xi[j] for j in range(m))
            pred = 1 / (1 + math.exp(-max(min(z, 20), -20)))
            err = pred - yi
            grad[0] += err
            for j in range(m):
                grad[j + 1] += err * xi[j]
        for j in range(m + 1):
            w[j] -= lr * grad[j] / n
    return w


def split_data(rows: List[Dict[str, object]], ratio: float = 0.8, seed: int = RANDOM_STATE) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    random.seed(seed)
    rows_copy = rows[:]
    random.shuffle(rows_copy)
    cut = int(len(rows_copy) * ratio)
    return rows_copy[:cut], rows_copy[cut:]


def predict_proba(weights: List[float], X: List[List[float]]) -> List[float]:
    probs: List[float] = []
    for xi in X:
        z = weights[0] + sum(weights[j + 1] * xi[j] for j in range(len(xi)))
        p = 1 / (1 + math.exp(-max(min(z, 20), -20)))
        probs.append(p)
    return probs


def evaluate(y_true: List[int], probs: List[float], threshold: float = 0.5) -> ExperimentArtifacts:
    y_pred = [1 if p >= threshold else 0 for p in probs]
    tp = sum(1 for a, p in zip(y_true, y_pred) if a == 1 and p == 1)
    tn = sum(1 for a, p in zip(y_true, y_pred) if a == 0 and p == 0)
    fp = sum(1 for a, p in zip(y_true, y_pred) if a == 0 and p == 1)
    fn = sum(1 for a, p in zip(y_true, y_pred) if a == 1 and p == 0)

    total = len(y_true)
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # approximate ROC-AUC (rank method)
    pairs = sorted(zip(probs, y_true), key=lambda x: x[0])
    rank_sum = 0.0
    pos = sum(y_true)
    neg = len(y_true) - pos
    for idx, (_, label) in enumerate(pairs, start=1):
        if label == 1:
            rank_sum += idx
    auc = (rank_sum - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else 0.0

    metrics = [("accuracy", acc), ("precision", precision), ("recall", recall), ("f1", f1), ("roc_auc", auc)]
    return ExperimentArtifacts(metrics=metrics, top_coefficients=[], confusion_matrix=[[tn, fp], [fn, tp]])


def save_outputs(
    rows: List[Dict[str, object]],
    artifacts: ExperimentArtifacts,
    feature_names: List[str],
    weights: List[float],
    out_dir: str,
) -> None:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    fields = list(rows[0].keys())
    with (root / "customer_churn_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with (root / "model_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in artifacts.metrics:
            writer.writerow([k, round(v, 4)])

    ranked = sorted(zip(feature_names, weights[1:]), key=lambda x: abs(x[1]), reverse=True)[:15]
    with (root / "top_feature_importance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "coefficient"])
        for feature, coef in ranked:
            writer.writerow([feature, round(coef, 4)])

    with (root / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["", "Pred_No_Churn", "Pred_Churn"])
        writer.writerow(["Actual_No_Churn", artifacts.confusion_matrix[0][0], artifacts.confusion_matrix[0][1]])
        writer.writerow(["Actual_Churn", artifacts.confusion_matrix[1][0], artifacts.confusion_matrix[1][1]])


def run_pipeline(out_dir: str = "outputs") -> None:
    rows = generate_customer_data()
    train_rows, test_rows = split_data(rows)

    feature_names, cat_values = build_feature_space(train_rows)
    X_train, y_train = vectorize(train_rows, feature_names, cat_values)
    X_test, y_test = vectorize(test_rows, feature_names, cat_values)

    weights = train_logistic_regression(X_train, y_train)
    probs = predict_proba(weights, X_test)
    artifacts = evaluate(y_test, probs)

    save_outputs(rows, artifacts, feature_names, weights, out_dir)

    print("Customer Churn Prediction Analysis completed.")
    print("\nModel Metrics")
    for name, value in artifacts.metrics:
        print(f"- {name}: {value:.4f}")


if __name__ == "__main__":
    run_pipeline()
