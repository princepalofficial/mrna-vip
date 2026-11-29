import numpy as np
from src.dashboard import build_dashboard

# Week 1 data
risk = np.load("outputs/risk_metrics.npz")
y_test = risk["y_test"]
y_scores = risk["y_scores"]

# Week 2 data
attention = np.load("outputs/attention_data.npz")
attention_weights = attention["attention_weights"]
sequence = str(attention["sequence"].item())

# Week 3 RAG latency
rag_times = [0.0272, 0.014, 0.0159, 0.016, 0.0118]
rag_average = float(np.mean(rag_times))

latencies = {
    "RAG Average": rag_average
}

# Generate dashboard
build_dashboard(
    y_test,
    y_scores,
    attention_weights,
    sequence,
    latencies,
    "outputs/figures/dashboard.png"
)

print("Dashboard created!")