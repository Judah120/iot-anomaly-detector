"""
IoT Synthetic Data Generator
------------------------------
Reproduces the exact synthetic data generation methodology from:

  Idowu J. (2025). "Deploying Isolation Forest at the Edge:
  A Synthetic Data-driven Approach for Real-time IoT Anomaly Detection."
  IRE Journals, 8(7), 643-652.
  doi: 10.13140/RG.2.2.23518.14408

Data structure:
  - Temperature: Normal distribution (mean=25, std=2), 1000 samples
  - Humidity:    Uniform distribution (30-70), 1000 samples

Anomaly types injected:
  1. Outliers      — 100 random points with temperature +20
  2. Drift         — last 500 points with temperature +5
  3. Seasonal      — sinusoidal pattern added to temperature
"""

import numpy as np
import pandas as pd


def generate_iot_data(
    n_samples: int = 1000,
    temp_mean: float = 25.0,
    temp_std: float = 2.0,
    humidity_low: float = 30.0,
    humidity_high: float = 70.0,
    seed: int = 42
) -> pd.DataFrame:
    """Generate baseline synthetic IoT sensor data."""
    rng = np.random.default_rng(seed)

    temperature = rng.normal(loc=temp_mean, scale=temp_std, size=n_samples)
    humidity    = rng.uniform(low=humidity_low, high=humidity_high, size=n_samples)

    df = pd.DataFrame({
        "timestamp":   pd.date_range("2024-01-01", periods=n_samples, freq="1min"),
        "temperature": temperature,
        "humidity":    humidity,
    })
    return df


def inject_outliers(df: pd.DataFrame, n_outliers: int = 100,
                    magnitude: float = 20.0, seed: int = 42) -> tuple:
    """
    Inject outlier anomalies: randomly select n_outliers points
    and add magnitude to temperature. Returns modified df and indices.
    """
    rng = np.random.default_rng(seed)
    df  = df.copy()
    outlier_indices = rng.choice(len(df), size=n_outliers, replace=False)
    df.loc[outlier_indices, "temperature"] += magnitude
    return df, outlier_indices


def inject_drift(df: pd.DataFrame, start_frac: float = 0.5,
                 magnitude: float = 5.0) -> pd.DataFrame:
    """
    Inject drift anomaly: increase temperature for the last
    (1 - start_frac) fraction of samples by magnitude.
    """
    df    = df.copy()
    start = int(len(df) * start_frac)
    df.loc[start:, "temperature"] += magnitude
    return df


def inject_seasonal(df: pd.DataFrame, amplitude: float = 3.0,
                    period: float = 200.0) -> pd.DataFrame:
    """
    Inject seasonal pattern: add sinusoidal variation to temperature.
    """
    df = df.copy()
    t  = np.arange(len(df))
    df["temperature"] += amplitude * np.sin(2 * np.pi * t / period)
    return df


def build_ground_truth(n_samples: int, outlier_indices: np.ndarray,
                       drift_start: int) -> np.ndarray:
    """
    Build ground truth labels:
      1 = anomalous (outlier or drift region)
      0 = normal
    """
    labels = np.zeros(n_samples, dtype=int)
    labels[outlier_indices] = 1
    labels[drift_start:]    = 1
    return labels


def build_full_dataset(
    n_samples: int = 1000,
    n_outliers: int = 100,
    outlier_magnitude: float = 20.0,
    drift_magnitude: float = 5.0,
    seasonal_amplitude: float = 3.0,
    seed: int = 42
) -> tuple:
    """
    Full pipeline: generate, inject all anomaly types, build ground truth.

    Returns:
        df             — full DataFrame with all anomalies injected
        ground_truth   — binary labels (0=normal, 1=anomaly)
        outlier_indices — indices of injected outliers
        drift_start     — index where drift begins
    """
    df = generate_iot_data(n_samples=n_samples, seed=seed)
    df, outlier_indices = inject_outliers(df, n_outliers=n_outliers,
                                          magnitude=outlier_magnitude, seed=seed)
    df = inject_drift(df, start_frac=0.5, magnitude=drift_magnitude)
    df = inject_seasonal(df, amplitude=seasonal_amplitude)

    drift_start  = n_samples // 2
    ground_truth = build_ground_truth(n_samples, outlier_indices, drift_start)

    return df, ground_truth, outlier_indices, drift_start
