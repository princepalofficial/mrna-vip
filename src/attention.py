import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

VOCAB = ['A', 'C', 'G', 'U']
EMBED_DIM = 8

# Toy learnable embedding table: one vector per nucleotide
embedding_table = {base: np.random.randn(EMBED_DIM) for base in VOCAB}


def encode_sequence(sequence: str) -> np.ndarray:
    """Turn a string like 'ACGU...' into a (seq_len, embed_dim) matrix."""
    return np.stack([embedding_table[base] for base in sequence])


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True) # numerical stability
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def self_attention(X: np.ndarray, d_k: int = EMBED_DIM):
    """
    X: (seq_len, embed_dim) input embeddings
    Returns: attention_weights (seq_len, seq_len), output (seq_len, embed_dim)
    """
    seq_len, embed_dim = X.shape

    W_q = np.random.randn(embed_dim, d_k) * 0.1
    W_k = np.random.randn(embed_dim, d_k) * 0.1
    W_v = np.random.randn(embed_dim, d_k) * 0.1

    Q = X @ W_q
    K = X @ W_k
    V = X @ W_v

    scores = (Q @ K.T) / np.sqrt(d_k)   # (seq_len, seq_len)
    attention_weights = softmax(scores) # rows sum to 1
    output = attention_weights @ V     # (seq_len, d_k)

    return attention_weights, output


def plot_attention(attention_weights: np.ndarray, sequence: str, save_path: str):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(attention_weights, cmap='viridis')
    ax.set_xticks(range(len(sequence)))
    ax.set_yticks(range(len(sequence)))
    ax.set_xticklabels(list(sequence))
    ax.set_yticklabels(list(sequence))
    ax.set_xlabel('Attending TO position')
    ax.set_ylabel('Attending FROM position')
    ax.set_title('mRNA Sequence Self-Attention Weights')

    fig.colorbar(im, label='Attention weight')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


if __name__ == '__main__':
    sequence = 'ACGUACGUACGGCUA'
    X = encode_sequence(sequence)
    weights, output = self_attention(X)
    np.savez("outputs/attention_data.npz",attention_weights=weights, sequence=sequence)
    assert np.allclose(weights.sum(axis=1), 1.0), 'Softmax rows must sum to 1'
    plot_attention(weights, sequence, 'outputs/figures/attention_heatmap.png')