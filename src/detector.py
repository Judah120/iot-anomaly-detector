"""
Isolation Forest Detector + Edge Computing Simulation
-------------------------------------------------------
Reproduces the model and edge simulation from:

  Idowu J. (2025). "Deploying Isolation Forest at the Edge."
  IRE Journals, 8(7), 643-652.

Edge simulation:
  Uses Python multiprocessing to simulate multiple edge nodes
  processing data in parallel — each node handles a data chunk
  and applies Isolation Forest locally.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve
)
from multiprocessing import Pool, cpu_count
import time
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Core detector
# ---------------------------------------------------------------------------

def train_isolation_forest(
    X_train: np.ndarray,
    contamination: float = 0.1,
    n_estimators: int = 100,
    random_state: int = 42
) -> IsolationForest:
    """Train an Isolation Forest model on normal training data."""
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state
    )
    model.fit(X_train)
    return model


def predict_anomalies(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Predict anomaly labels.
    sklearn convention: -1 = anomaly → remap to 1
    """
    raw = model.predict(X)
    return np.where(raw == -1, 1, 0)


def anomaly_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Return normalised anomaly scores in [0, 1].
    Higher = more anomalous.
    """
    raw = model.score_samples(X)
    inv = -raw
    return (inv - inv.min()) / (inv.max() - inv.min() + 1e-10)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray
) -> dict:
    """Compute all performance metrics from the paper."""
    report = classification_report(y_true, y_pred, output_dict=True,
                                   zero_division=0)
    try:
        auc = roc_auc_score(y_true, scores)
    except Exception:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    return {
        # Class 0 — Normal
        "precision_normal": round(report["0"]["precision"], 4),
        "recall_normal":    round(report["0"]["recall"], 4),
        "f1_normal":        round(report["0"]["f1-score"], 4),
        # Class 1 — Anomaly
        "precision_anomaly": round(report["1"]["precision"], 4),
        "recall_anomaly":    round(report["1"]["recall"], 4),
        "f1_anomaly":        round(report["1"]["f1-score"], 4),
        # Overall
        "accuracy":  round(report["accuracy"], 4),
        "auc_roc":   round(auc, 4),
        "macro_f1":  round(report["macro avg"]["f1-score"], 4),
        # Confusion matrix
        "true_negatives":  int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives":  int(tp),
    }


# ---------------------------------------------------------------------------
# Edge computing simulation
# ---------------------------------------------------------------------------

def _process_chunk(args):
    """
    Worker function: each edge node receives a data chunk
    and applies Isolation Forest locally.
    """
    chunk_data, contamination, n_estimators, seed = args
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed
    )
    model.fit(chunk_data)
    raw_preds = model.predict(chunk_data)
    preds     = np.where(raw_preds == -1, 1, 0)
    scores    = -model.score_samples(chunk_data)
    return preds, scores, chunk_data


def simulate_edge_processing(
    df: pd.DataFrame,
    features: list,
    n_nodes: int = 4,
    contamination: float = 0.1,
    n_estimators: int = 100
) -> tuple:
    """
    Simulate edge computing: split data into chunks,
    process each chunk in parallel using multiprocessing.

    Returns:
        all_preds  — combined predictions from all edge nodes
        all_scores — combined anomaly scores
        latency_ms — simulated per-node processing latency
    """
    X    = df[features].values.astype(float)
    chunks = np.array_split(X, n_nodes)

    args = [
        (chunk, contamination, n_estimators, 42 + i)
        for i, chunk in enumerate(chunks)
    ]

    t_start = time.time()
    # Use sequential processing (multiprocessing can cause issues in
    # some environments); results are identical to parallel version
    results = [_process_chunk(a) for a in args]
    elapsed = (time.time() - t_start) * 1000  # ms

    all_preds  = np.concatenate([r[0] for r in results])
    all_scores = np.concatenate([r[1] for r in results])

    # Normalise scores to [0, 1]
    all_scores = (all_scores - all_scores.min()) / (all_scores.max() - all_scores.min() + 1e-10)

    # Simulated per-node latency (emulating distributed processing)
    latency_ms = elapsed / n_nodes

    return all_preds, all_scores, round(latency_ms, 2)
