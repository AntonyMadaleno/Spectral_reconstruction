import numpy as np
import math
from tqdm import tqdm

# Try importing CuPy; fallback to NumPy if unavailable
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = np  # fallback to numpy
    GPU_AVAILABLE = False

from itertools import combinations
from typing import Callable, List


def klpd_distance(data, reference, xp=np):
    data = xp.where(data == 0, 1e-9, data)
    reference = xp.where(reference == 0, 1e-9, reference)

    k1 = xp.sum(data, axis=-1)
    k2 = xp.sum(reference, axis=-1)

    ep = 1e-6
    if data.ndim > 1:
        N1 = (data / k1[:, xp.newaxis]) + ep
    else:
        N1 = (data / k1) + ep

    if reference.ndim > 1:
        N2 = (reference / k2[:, xp.newaxis]) + ep
    else:
        N2 = (reference / k2) + ep

    min_val = 1e-12
    ratio_N = xp.clip(N1 / N2, min_val, None)
    ratio_N_inv = xp.clip(N2 / N1, min_val, None)
    ratio_k = xp.clip(k1 / k2, min_val, None)

    p1 = N1 * xp.log(ratio_N)
    p2 = N2 * xp.log(ratio_N_inv)

    G = k1 * xp.sum(p1, axis=-1) + k2 * xp.sum(p2, axis=-1)
    W = (k1 - k2) * xp.log(ratio_k)

    return G + W


def shannon_entropy_joint(data: np.ndarray, bins: int = 30) -> float:
    """
    Compute Shannon entropy of joint distribution via a k-dimensional histogram.

    Args:
        data: array shape (n_samples, k_dims)
        bins: number of bins per dimension

    Returns:
        joint entropy (bits)
    """
    # Build k-dimensional histogram
    hist, _ = np.histogramdd(data, bins=[bins] * data.shape[1], density=True)
    # Normalize to probability
    p = hist / np.sum(hist)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def compute_distance_matrix(spectra: np.ndarray, distance_fn: Callable, xp=np) -> np.ndarray:
    """
    Compute full pairwise distance matrix for spectra.
    """
    n = spectra.shape[0]
    dist_matrix = xp.zeros((n, n), dtype=spectra.dtype)
    for i in range(n):
        dist_matrix[i] = distance_fn(spectra[i:i+1], spectra)
    return dist_matrix


def subset_entropy(indices: List[int], dist_matrix: np.ndarray, bins: int = 30) -> float:
    """
    Compute joint entropy of distances from all spectra to k reference spectra.

    Args:
        indices: list of k reference spectrum indices
        dist_matrix: full (n, n) distance matrix
        bins: number of bins per dimension

    Returns:
        joint Shannon entropy (bits)
    """
    # Gather for each spectrum j the vector of distances to each reference i in indices
    data = dist_matrix[:, indices]  # shape (n_spectra, k)
    # Compute joint entropy over k-dimensional histogram
    return shannon_entropy_joint(data, bins=bins)


def find_k_max_entropy_subset(
    spectra: np.ndarray,
    k: int,
    distance_fn: Callable = klpd_distance,
    bins: int = 30,
    max_trials: int = None,
    opti = 1
) -> List[int]:
    """
    Select k reference spectra maximizing joint Shannon entropy of distance distributions.
    """
    xp = cp if GPU_AVAILABLE else np

    # Compute full distance matrix
    spectra_xp = xp.asarray(spectra)
    dist_matrix_xp = compute_distance_matrix(spectra_xp, distance_fn, xp=xp)
    dist_matrix = cp.asnumpy(dist_matrix_xp) if GPU_AVAILABLE else dist_matrix_xp

    n = spectra.shape[0]
    total_combinations = math.comb(n, k)
    exhaustive = max_trials is None and total_combinations <= 10000

    best_entropy = -np.inf
    if opti != 1:
        best_entropy = np.inf
    best_subset = None

    if exhaustive:
        for subset in tqdm(combinations(range(n), k)):
            ent = subset_entropy(list(subset), dist_matrix, bins=bins)
            if ent > best_entropy:
                best_entropy = ent
                best_subset = subset
    else:
        trials = max_trials or min(10000, total_combinations)
        for _ in tqdm(range(trials)):
            subset = tuple(np.random.choice(n, size=k, replace=False))
            ent = subset_entropy(list(subset), dist_matrix, bins=bins)
            if opti == 1:
                if ent > best_entropy:
                    best_entropy = ent
                    best_subset = subset
            else:
                if ent < best_entropy:
                    best_entropy = ent
                    best_subset = subset

    return list(best_subset)

# Example usage
if __name__ == "__main__":
    from tkinter import  filedialog as fd
    import matplotlib.pyplot as plt

    # Generate dummy data
    spectra = np.load(fd.askopenfilename())
    k = 1

    bin_count = int( np.power(1.0 + np.log2(spectra.shape[0]), 1.0/k) )
    print(bin_count)

    selected = find_k_max_entropy_subset(
        spectra,
        k,
        distance_fn=klpd_distance,
        bins=bin_count,
        max_trials=10000,
        opti = 1
    )

    # Plot the selected spectra
    selected_spectra = spectra[selected]
    x = np.arange(spectra.shape[1])

    plt.figure(figsize=(10, 6))
    for i, spec in enumerate(selected_spectra):
        plt.plot(x, spec, label=f"Spectrum {selected[i]}")

    plt.xlabel("Band")
    plt.ylabel("Reflectance")
    plt.title("Selected Spectra Maximizing Entropy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

