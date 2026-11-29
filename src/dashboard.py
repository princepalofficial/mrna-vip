import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


def build_dashboard(y_test, y_scores, attention_weights, sequence, latencies: dict, save_path: str):

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)

    axes[0].plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
    axes[0].plot([0, 1], [0, 1], linestyle='--', color='gray')
    axes[0].set_title('Risk Classifier ROC Curve')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].legend()

    # Panel B: Attention Heatmap
    axes[1].imshow(attention_weights, cmap='viridis')
    axes[1].set_xticks(range(len(sequence)))
    axes[1].set_yticks(range(len(sequence)))
    axes[1].set_xticklabels(list(sequence), fontsize=7)
    axes[1].set_yticklabels(list(sequence), fontsize=7)
    axes[1].set_title('mRNA Self-Attention Weights')

    # Panel C: Latency Comparison
    axes[2].bar(list(latencies.keys()), list(latencies.values()),
                color=['#0F6E6E', '#1F3A5F'])
    axes[2].text(0.5, 0.90, "LLM report generation: Not Available", transform=axes[2].transAxes, 
                 fontsize=9, color='red', ha='center')
    axes[2].set_title('Pipeline Stage Latency (seconds)')
    axes[2].set_ylabel('Seconds')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)