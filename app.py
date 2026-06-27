"""
IoT Anomaly Detection — Interactive Demo
------------------------------------------
Streamlit app companion to:

  Idowu J. (2025). "Deploying Isolation Forest at the Edge:
  A Synthetic Data-driven Approach for Real-time IoT Anomaly Detection."
  IRE Journals, 8(7), 643-652.
  doi: 10.13140/RG.2.2.23518.14408

Features:
  - Upload your own CSV or use the paper's synthetic dataset
  - Configure anomaly injection (outliers, drift, seasonal)
  - Run Isolation Forest with adjustable contamination
  - Simulate edge computing across multiple nodes
  - Live visualisation of anomaly scores and detections
  - Full performance metrics (Precision, Recall, F1, AUC-ROC)
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data_gen import (
    generate_iot_data, inject_outliers, inject_drift,
    inject_seasonal, build_ground_truth, build_full_dataset
)
from detector import (
    train_isolation_forest, predict_anomalies,
    anomaly_scores, evaluate_model, simulate_edge_processing
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="IoT Anomaly Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .metric-box {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #58a6ff;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8b949e;
        margin-top: 4px;
    }
    .finding-box {
        background: #161b22;
        border-left: 3px solid #58a6ff;
        border-radius: 4px;
        padding: 12px 16px;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #c9d1d9;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.image("https://img.shields.io/badge/IRE%20Journals-2025-blue", width=160)
st.sidebar.title("⚙️ Configuration")

st.sidebar.markdown("### 📡 Data Source")
data_source = st.sidebar.radio(
    "Choose data source",
    ["Use paper's synthetic dataset", "Upload your own CSV"]
)

# --- Data parameters ---
st.sidebar.markdown("### 🧪 Synthetic Data Parameters")
n_samples = st.sidebar.slider("Number of samples", 200, 2000, 1000, 100)
temp_mean = st.sidebar.slider("Temperature mean (°C)", 15.0, 35.0, 25.0, 0.5)
temp_std  = st.sidebar.slider("Temperature std dev", 0.5, 5.0, 2.0, 0.5)

st.sidebar.markdown("### 💉 Anomaly Injection")
inject_out = st.sidebar.checkbox("Inject outliers", value=True)
n_outliers = st.sidebar.slider("Number of outliers", 10, 200, 100, 10,
                                disabled=not inject_out)
outlier_mag = st.sidebar.slider("Outlier magnitude (+°C)", 5.0, 30.0, 20.0, 1.0,
                                 disabled=not inject_out)

inject_dr = st.sidebar.checkbox("Inject drift", value=True)
drift_mag = st.sidebar.slider("Drift magnitude (+°C)", 1.0, 10.0, 5.0, 0.5,
                               disabled=not inject_dr)

inject_sea = st.sidebar.checkbox("Inject seasonal pattern", value=True)
sea_amp   = st.sidebar.slider("Seasonal amplitude", 0.5, 8.0, 3.0, 0.5,
                               disabled=not inject_sea)

st.sidebar.markdown("### 🌲 Isolation Forest")
contamination = st.sidebar.slider(
    "Contamination", 0.01, 0.5, 0.1, 0.01,
    help="Expected proportion of anomalies in the data"
)
n_estimators = st.sidebar.slider("n_estimators", 50, 300, 100, 50)

st.sidebar.markdown("### 🖧 Edge Simulation")
n_nodes = st.sidebar.slider("Edge nodes", 2, 8, 4, 1)

run_btn = st.sidebar.button("▶  Run Detection", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "📄 **Paper:** [Deploying Isolation Forest at the Edge](https://doi.org/10.13140/RG.2.2.23518.14408)  \n"
    "👤 **Author:** Judah Idowu  \n"
    "🔗 **GitHub:** [judahidowu](https://github.com/judahidowu)"
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title("🔍 IoT Anomaly Detection — Interactive Demo")
st.markdown(
    "**Companion app for:** *Deploying Isolation Forest at the Edge: "
    "A Synthetic Data-driven Approach for Real-time IoT Anomaly Detection* "
    "(Idowu, IRE Journals, 2025)"
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Load / generate data
# ---------------------------------------------------------------------------

@st.cache_data
def get_synthetic_data(n_samples, temp_mean, temp_std,
                       inject_out, n_outliers, outlier_mag,
                       inject_dr, drift_mag,
                       inject_sea, sea_amp):
    from data_gen import generate_iot_data, inject_outliers, inject_drift, inject_seasonal, build_ground_truth
    df = generate_iot_data(n_samples=n_samples, temp_mean=temp_mean,
                           temp_std=temp_std, seed=42)
    outlier_indices = np.array([])
    drift_start     = n_samples  # default: no drift

    if inject_out:
        df, outlier_indices = inject_outliers(df, n_outliers=n_outliers,
                                               magnitude=outlier_mag, seed=42)
    if inject_dr:
        df          = inject_drift(df, start_frac=0.5, magnitude=drift_mag)
        drift_start = n_samples // 2
    if inject_sea:
        df = inject_seasonal(df, amplitude=sea_amp)

    ground_truth = build_ground_truth(n_samples, outlier_indices.astype(int), drift_start)
    return df, ground_truth, outlier_indices


if not run_btn:
    # Welcome state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1:** Configure parameters in the sidebar")
    with col2:
        st.info("**Step 2:** Click ▶ Run Detection")
    with col3:
        st.info("**Step 3:** Explore results across all tabs")

    st.markdown("### About This Demo")
    st.markdown("""
    This interactive application reproduces and extends the experimental methodology from the published paper.
    It allows you to:

    - **Recreate the paper's exact dataset** — 1000 synthetic IoT sensor samples with temperature and humidity readings
    - **Control anomaly injection** — configure outliers, drift, and seasonal patterns independently
    - **Run Isolation Forest** — adjust contamination and number of estimators
    - **Simulate edge computing** — watch how the model performs when distributed across multiple parallel edge nodes
    - **Upload your own data** — test the detector on real network traffic CSV files
    """)

    st.markdown("### Paper Summary")
    st.markdown("""
    > *This research addresses the challenge of detecting network anomalies in IoT environments
    by developing and evaluating AI-driven methodologies, specifically deploying Isolation Forest
    at the edge. A synthetic data-driven approach using statistical modeling generates datasets
    that mimic real-world IoT scenarios.*

    **Key findings from the paper:**
    - Isolation Forest is effective for simple anomalies (outliers, drift) — reducing false positives
    - Edge computing simulation demonstrates feasibility of real-time detection with reduced latency
    - Performance is limited on complex anomaly patterns, motivating future hybrid approaches
    """)
    st.stop()

# ---------------------------------------------------------------------------
# Run detection
# ---------------------------------------------------------------------------

with st.spinner("Generating data and running detection..."):

    if data_source == "Use paper's synthetic dataset":
        df, ground_truth, outlier_indices = get_synthetic_data(
            n_samples, temp_mean, temp_std,
            inject_out, n_outliers, outlier_mag,
            inject_dr, drift_mag,
            inject_sea, sea_amp
        )
        features = ["temperature", "humidity"]

    else:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is None:
            st.warning("Please upload a CSV file or switch to the synthetic dataset.")
            st.stop()
        df = pd.read_csv(uploaded)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 1:
            st.error("CSV must contain at least one numeric column.")
            st.stop()
        features = st.multiselect("Select feature columns", numeric_cols,
                                   default=numeric_cols[:2])
        if not features:
            st.stop()
        ground_truth = np.zeros(len(df), dtype=int)
        outlier_indices = np.array([])

    X = df[features].values.astype(float)

    # Train + predict (standard mode)
    model  = train_isolation_forest(X, contamination=contamination,
                                     n_estimators=n_estimators)
    preds  = predict_anomalies(model, X)
    scores = anomaly_scores(model, X)
    metrics = evaluate_model(ground_truth, preds, scores)

    # Edge simulation
    edge_preds, edge_scores, latency = simulate_edge_processing(
        df, features, n_nodes=n_nodes, contamination=contamination,
        n_estimators=n_estimators
    )
    edge_metrics = evaluate_model(ground_truth, edge_preds, edge_scores)

# ---------------------------------------------------------------------------
# Results tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "📈 Time Series", "🎯 Performance Metrics",
    "🖧 Edge Simulation", "📋 Data Explorer"
])

# --------------------------------------------------------
# TAB 1: Overview
# --------------------------------------------------------
with tab1:
    st.subheader("Detection Summary")

    n_anomalies_detected = int(preds.sum())
    n_true_anomalies     = int(ground_truth.sum())
    pct_detected         = n_anomalies_detected / max(len(preds), 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Samples", f"{len(df):,}")
    with c2:
        st.metric("Anomalies Detected", f"{n_anomalies_detected:,}",
                  delta=f"{pct_detected:.1f}% of data")
    with c3:
        st.metric("True Anomalies (GT)", f"{n_true_anomalies:,}")
    with c4:
        st.metric("AUC-ROC", f"{metrics['auc_roc']:.4f}")

    st.markdown("---")

    # Anomaly score distribution
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### Anomaly Score Distribution")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        ax.hist(scores[ground_truth == 0], bins=40, alpha=0.7,
                color="#3fb950", label="Normal", density=True)
        ax.hist(scores[ground_truth == 1], bins=40, alpha=0.7,
                color="#f78166", label="Anomaly", density=True)
        ax.set_xlabel("Anomaly Score", color="#c9d1d9", fontsize=9)
        ax.set_ylabel("Density", color="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#c9d1d9")
        ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
                  labelcolor="#c9d1d9")
        for sp in ax.spines.values():
            sp.set_edgecolor("#21262d")
        ax.grid(True, color="#21262d", linewidth=0.5, linestyle="--", alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("##### ROC Curve")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        if ground_truth.sum() > 0:
            fpr, tpr, _ = roc_curve(ground_truth, scores)
            ax.plot(fpr, tpr, color="#58a6ff", linewidth=2.2,
                    label=f"AUC = {metrics['auc_roc']:.4f}")
            ax.fill_between(fpr, tpr, alpha=0.08, color="#58a6ff")
        ax.plot([0, 1], [0, 1], color="#6e7681", linewidth=1,
                linestyle="--", label="Random baseline")
        ax.set_xlabel("False Positive Rate", color="#c9d1d9", fontsize=9)
        ax.set_ylabel("True Positive Rate", color="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#c9d1d9")
        ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
                  labelcolor="#c9d1d9")
        for sp in ax.spines.values():
            sp.set_edgecolor("#21262d")
        ax.grid(True, color="#21262d", linewidth=0.5, linestyle="--", alpha=0.6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Key findings from paper
    st.markdown("---")
    st.markdown("##### Key Findings from the Paper")
    st.markdown("""
    <div class="finding-box">
    ✅ <strong>Isolation Forest effectively detects outliers and drift</strong> —
    simple anomaly types are isolated via short partition paths in random decision trees.
    </div>
    <div class="finding-box">
    ✅ <strong>High precision for normal class</strong> —
    the model is conservative about flagging anomalies, reducing false positives.
    </div>
    <div class="finding-box">
    ⚠️ <strong>Limited recall for complex anomalies</strong> —
    seasonal patterns and subtle drifts challenge the unsupervised baseline,
    motivating hybrid approaches in future work.
    </div>
    <div class="finding-box">
    🖧 <strong>Edge computing is feasible</strong> —
    distributed processing across parallel nodes demonstrates real-time detection
    with reduced per-node latency.
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------------
# TAB 2: Time Series
# --------------------------------------------------------
with tab2:
    st.subheader("Temperature Time Series with Detected Anomalies")

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    fig.patch.set_facecolor("#0d1117")
    t = np.arange(len(df))

    for ax, col, color, label in zip(
        axes,
        ["temperature", "humidity"],
        ["#58a6ff", "#3fb950"],
        ["Temperature (°C)", "Humidity (%)"]
    ):
        if col not in df.columns:
            continue
        ax.set_facecolor("#161b22")
        ax.plot(t, df[col].values, color=color, linewidth=0.8,
                alpha=0.9, label=label)

        # Overlay detected anomalies
        anomaly_mask = preds == 1
        ax.scatter(t[anomaly_mask], df[col].values[anomaly_mask],
                   color="#f78166", s=12, zorder=5, alpha=0.8,
                   label="Detected anomaly")

        # Shade drift region
        if inject_dr:
            drift_start = len(df) // 2
            ax.axvspan(drift_start, len(df), alpha=0.06, color="#e3b341",
                       label="Drift region")

        ax.set_ylabel(label, color="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#c9d1d9")
        ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
                  labelcolor="#c9d1d9", loc="upper left")
        for sp in ax.spines.values():
            sp.set_edgecolor("#21262d")
        ax.grid(True, color="#21262d", linewidth=0.4, linestyle="--", alpha=0.5)

    axes[-1].set_xlabel("Sample index", color="#c9d1d9", fontsize=9)
    plt.suptitle("IoT Sensor Readings with Isolation Forest Detections",
                 color="#c9d1d9", fontsize=11, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Anomaly score over time
    st.markdown("##### Anomaly Score Over Time")
    fig, ax = plt.subplots(figsize=(12, 3))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.plot(t, scores, color="#58a6ff", linewidth=0.8, alpha=0.85)
    ax.axhline(0.5, color="#f78166", linewidth=1.2, linestyle="--",
               label="Decision threshold (0.5)")
    ax.fill_between(t, scores, 0.5, where=(scores >= 0.5),
                    alpha=0.15, color="#f78166", label="Flagged region")
    ax.set_xlabel("Sample index", color="#c9d1d9", fontsize=9)
    ax.set_ylabel("Anomaly Score", color="#c9d1d9", fontsize=9)
    ax.tick_params(colors="#c9d1d9")
    ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
              labelcolor="#c9d1d9")
    for sp in ax.spines.values():
        sp.set_edgecolor("#21262d")
    ax.grid(True, color="#21262d", linewidth=0.4, linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# --------------------------------------------------------
# TAB 3: Performance Metrics
# --------------------------------------------------------
with tab3:
    st.subheader("Performance Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("##### Class 0 — Normal Traffic")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{metrics['precision_normal']:.4f}")
        m2.metric("Recall",    f"{metrics['recall_normal']:.4f}")
        m3.metric("F1-Score",  f"{metrics['f1_normal']:.4f}")

        st.markdown("##### Class 1 — Anomalous Traffic")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{metrics['precision_anomaly']:.4f}")
        m2.metric("Recall",    f"{metrics['recall_anomaly']:.4f}")
        m3.metric("F1-Score",  f"{metrics['f1_anomaly']:.4f}")

        st.markdown("##### Overall")
        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy",  f"{metrics['accuracy']:.4f}")
        m2.metric("AUC-ROC",   f"{metrics['auc_roc']:.4f}")
        m3.metric("Macro F1",  f"{metrics['macro_f1']:.4f}")

    with col2:
        st.markdown("##### Confusion Matrix")
        cm_data = np.array([
            [metrics["true_negatives"],  metrics["false_positives"]],
            [metrics["false_negatives"], metrics["true_positives"]]
        ])

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        im = ax.imshow(cm_data, cmap="Blues")

        cell_labels = [
            ["True Negative\n(Normal → Normal)", "False Positive\n(Normal → Attack)"],
            ["False Negative\n(Attack → Normal)", "True Positive\n(Attack → Attack)"]
        ]
        for i in range(2):
            for j in range(2):
                val = cm_data[i, j]
                tc  = "black" if val > cm_data.max() * 0.5 else "white"
                ax.text(j, i, f"{val:,}\n{cell_labels[i][j]}",
                        ha="center", va="center", fontsize=9,
                        color=tc, fontweight="bold")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Normal", "Pred: Anomaly"],
                           color="#c9d1d9", fontsize=8)
        ax.set_yticklabels(["Actual: Normal", "Actual: Anomaly"],
                           color="#c9d1d9", fontsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#21262d")
        ax.set_title("Confusion Matrix", color="#c9d1d9", fontsize=10,
                     fontweight="bold", pad=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Contamination sweep
    st.markdown("---")
    st.markdown("##### Contamination Sensitivity")
    contam_vals = np.arange(0.01, 0.51, 0.02)
    f1s, aucs, accs = [], [], []

    for c in contam_vals:
        m_c = train_isolation_forest(X, contamination=float(c), n_estimators=n_estimators)
        p_c = predict_anomalies(m_c, X)
        s_c = anomaly_scores(m_c, X)
        ev  = evaluate_model(ground_truth, p_c, s_c)
        f1s.append(ev["f1_anomaly"])
        aucs.append(ev["auc_roc"])
        accs.append(ev["accuracy"])

    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.plot(contam_vals, aucs, color="#58a6ff", linewidth=2, marker="o",
            markersize=3, label="AUC-ROC")
    ax.plot(contam_vals, f1s,  color="#3fb950", linewidth=2, marker="s",
            markersize=3, label="F1 (anomaly)")
    ax.plot(contam_vals, accs, color="#e3b341", linewidth=2, marker="^",
            markersize=3, label="Accuracy")
    ax.axvline(contamination, color="#f78166", linewidth=1.5, linestyle="--",
               label=f"Current ({contamination})")
    ax.set_xlabel("Contamination", color="#c9d1d9", fontsize=9)
    ax.set_ylabel("Score", color="#c9d1d9", fontsize=9)
    ax.tick_params(colors="#c9d1d9")
    ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
              labelcolor="#c9d1d9")
    for sp in ax.spines.values():
        sp.set_edgecolor("#21262d")
    ax.grid(True, color="#21262d", linewidth=0.4, linestyle="--", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# --------------------------------------------------------
# TAB 4: Edge Simulation
# --------------------------------------------------------
with tab4:
    st.subheader("Edge Computing Simulation")
    st.markdown(
        "Each edge node receives a partition of the data and applies "
        "Isolation Forest locally. Results are then combined — simulating "
        "the distributed processing described in the paper."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Edge Nodes", n_nodes)
    c2.metric("Samples per Node", f"{len(df) // n_nodes:,}")
    c3.metric("Simulated Latency (per node)", f"{latency} ms")
    c4.metric("Edge AUC-ROC", f"{edge_metrics['auc_roc']:.4f}")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Standard vs. Edge Detection Comparison")

        compare_df = pd.DataFrame({
            "Metric": ["Precision (anomaly)", "Recall (anomaly)",
                       "F1 (anomaly)", "AUC-ROC", "Accuracy"],
            "Standard IF": [
                metrics["precision_anomaly"], metrics["recall_anomaly"],
                metrics["f1_anomaly"], metrics["auc_roc"], metrics["accuracy"]
            ],
            "Edge IF": [
                edge_metrics["precision_anomaly"], edge_metrics["recall_anomaly"],
                edge_metrics["f1_anomaly"], edge_metrics["auc_roc"],
                edge_metrics["accuracy"]
            ]
        })
        st.dataframe(compare_df.style.format({
            "Standard IF": "{:.4f}", "Edge IF": "{:.4f}"
        }), use_container_width=True)

    with col2:
        st.markdown("##### Simulated Latency vs. Node Count")
        nodes_range = list(range(1, 9))
        latencies = []
        for n in nodes_range:
            _, _, lat = simulate_edge_processing(
                df, features, n_nodes=n,
                contamination=contamination,
                n_estimators=n_estimators
            )
            latencies.append(lat)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")
        ax.plot(nodes_range, latencies, color="#58a6ff", marker="o",
                linewidth=2, markersize=6)
        ax.scatter([n_nodes], [latency], color="#f78166", s=80, zorder=5,
                   label=f"Current ({n_nodes} nodes)")
        ax.set_xlabel("Number of edge nodes", color="#c9d1d9", fontsize=9)
        ax.set_ylabel("Per-node latency (ms)", color="#c9d1d9", fontsize=9)
        ax.tick_params(colors="#c9d1d9")
        ax.legend(fontsize=8, facecolor="#161b22", edgecolor="#21262d",
                  labelcolor="#c9d1d9")
        for sp in ax.spines.values():
            sp.set_edgecolor("#21262d")
        ax.grid(True, color="#21262d", linewidth=0.4, linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Per-node breakdown
    st.markdown("##### Per-Node Detection Summary")
    X_arr = df[features].values.astype(float)
    chunks = np.array_split(X_arr, n_nodes)
    gt_chunks = np.array_split(ground_truth, n_nodes)
    node_rows = []
    for i, (chunk, gt_chunk) in enumerate(zip(chunks, gt_chunks)):
        from detector import train_isolation_forest, predict_anomalies, anomaly_scores, evaluate_model
        m = train_isolation_forest(chunk, contamination=contamination, n_estimators=n_estimators)
        p = predict_anomalies(m, chunk)
        s = anomaly_scores(m, chunk)
        ev = evaluate_model(gt_chunk, p, s)
        node_rows.append({
            "Node": f"Node {i+1}",
            "Samples": len(chunk),
            "Detected": int(p.sum()),
            "AUC-ROC": ev["auc_roc"],
            "F1 (anomaly)": ev["f1_anomaly"],
            "Recall": ev["recall_anomaly"],
        })
    node_df = pd.DataFrame(node_rows)
    st.dataframe(node_df.style.format({
        "AUC-ROC": "{:.4f}", "F1 (anomaly)": "{:.4f}", "Recall": "{:.4f}"
    }), use_container_width=True)


# --------------------------------------------------------
# TAB 5: Data Explorer
# --------------------------------------------------------
with tab5:
    st.subheader("Data Explorer")

    result_df = df.copy()
    result_df["anomaly_score"] = scores
    result_df["predicted"]     = preds
    result_df["ground_truth"]  = ground_truth
    result_df["correct"]       = (preds == ground_truth).astype(int)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total rows", f"{len(result_df):,}")
    col2.metric("Anomalies flagged", f"{preds.sum():,}")
    col3.metric("Correct predictions", f"{result_df['correct'].sum():,} / {len(result_df):,}")

    st.dataframe(
        result_df.style.format({
            "temperature":   "{:.2f}",
            "humidity":      "{:.2f}",
            "anomaly_score": "{:.4f}",
        }).applymap(
            lambda v: "background-color: #3d1a1a" if v == 1 else "",
            subset=["predicted"]
        ),
        use_container_width=True,
        height=400
    )

    # Download button
    csv = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download results as CSV",
        data=csv,
        file_name="iot_anomaly_results.csv",
        mime="text/csv"
    )
