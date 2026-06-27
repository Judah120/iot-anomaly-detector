# IoT Anomaly Detection — Interactive Demo

> Streamlit companion app for the published paper, making the research interactive and accessible.

**Author:** Judah Idowu · [judahidowu.lovable.app](https://judahidowu.lovable.app) · [LinkedIn](https://linkedin.com/in/judah-idowu)  
**Paper:** [Deploying Isolation Forest at the Edge: A Synthetic Data-driven Approach for Real-time IoT Anomaly Detection](https://doi.org/10.13140/RG.2.2.23518.14408)  
**Published:** IRE Journals, Volume 8, Issue 7, January 2025  
**Related repos:** [ueba-isolation-forest](https://github.com/judahidowu/ueba-isolation-forest) · [llm-injection-detector](https://github.com/judahidowu/llm-injection-detector)

---

## Overview

This application turns the paper's methodology into a live, interactive experiment. Instead of reading static figures, you can:

- Adjust synthetic data parameters and watch anomaly distributions shift in real time
- Configure exactly which anomaly types to inject — outliers, drift, seasonal patterns — independently
- Tune the Isolation Forest's contamination parameter and observe the precision/recall trade-off
- Run the edge computing simulation across 1–8 parallel nodes and compare per-node detection rates
- Upload your own network traffic CSV and run the detector against real data

---

## Paper Summary

The paper addresses the challenge of detecting anomalies in IoT network traffic where labelled datasets are scarce. The core methodology:

**Data generation:** Synthetic IoT sensor data is produced via statistical modelling — temperature readings drawn from N(25, 2²), humidity from Uniform(30, 70), 1000 samples total.

**Anomaly injection:** Three anomaly types are introduced:
- *Outliers* — 100 randomly selected points with temperature +20°C
- *Drift* — last 500 samples with temperature +5°C (gradual shift)
- *Seasonal pattern* — sinusoidal variation added across the full series

**Model:** Isolation Forest trained on the full dataset with `contamination="auto"`. Anomalies are isolated by their shorter-than-average partition paths in random decision trees.

**Edge simulation:** Python multiprocessing distributes the dataset across multiple simulated edge nodes, each running Isolation Forest locally — emulating real-time distributed detection with reduced latency.

**Key finding:** Isolation Forest is effective for simple anomalies (outliers, drift) but shows limited recall on complex or subtle patterns, motivating hybrid deep learning approaches in future work.

---

## Demo Screenshots

| Tab | Description |
|---|---|
| Overview | Anomaly score distribution + ROC curve |
| Time Series | Sensor readings with detected anomalies overlaid |
| Performance Metrics | Full classification report + confusion matrix + contamination sweep |
| Edge Simulation | Per-node breakdown + latency vs. node count |
| Data Explorer | Full results table with download |

---

## Quickstart

```bash
git clone https://github.com/judahidowu/iot-anomaly-detector
cd iot-anomaly-detector
pip install -r requirements.txt
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Project Structure

```
iot-anomaly-detector/
├── app.py              # Main Streamlit application
├── src/
│   ├── data_gen.py     # Synthetic IoT data generation + anomaly injection
│   └── detector.py     # Isolation Forest + edge computing simulation
├── requirements.txt
└── README.md
```

---

## Reproducing the Paper

To reproduce the exact experimental setup from the paper:

1. Set **Data Source** → "Use paper's synthetic dataset"
2. Set **Number of samples** → 1000
3. Set **Temperature mean** → 25, **std** → 2
4. Enable all three anomaly types: outliers (n=100, magnitude=20), drift (magnitude=5), seasonal (amplitude=3)
5. Set **Contamination** → 0.1, **n_estimators** → 100
6. Click **▶ Run Detection**

The app will reproduce the synthetic dataset from the paper and display the corresponding performance metrics.

---

## Upload Your Own Data

The app also accepts CSV files with numeric columns:

1. Switch **Data Source** → "Upload your own CSV"
2. Upload a CSV with at least one numeric feature column
3. Select which columns to use as features
4. Run the detector

This is useful for testing the methodology against real network traffic datasets (NSL-KDD, CICIDS2017, etc.).

---

## Citation

```bibtex
@article{idowu2025isolation,
  title   = {Deploying Isolation Forest at the Edge: A Synthetic Data-driven
             Approach for Real-time IoT Anomaly Detection},
  author  = {Idowu, Judah},
  journal = {Iconic Research and Engineering Journals},
  volume  = {8},
  number  = {7},
  pages   = {643--652},
  year    = {2025},
  doi     = {10.13140/RG.2.2.23518.14408}
}
```

---

## License

MIT
