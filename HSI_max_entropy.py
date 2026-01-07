# -*- coding: utf-8 -*-
"""
get_mean_spectrum(spectra, force_type=None, force_device=None)

Implementation with CuPy (GPU) fallback to NumPy (CPU).

Bilingual comments (English / Français).

Behaviour summary:
- `spectra` : array-like of shape (N, M). Can be a NumPy ndarray or a CuPy ndarray.
- `force_device` : None | 'CPU' | 'GPU'. If 'GPU' we try to run on CuPy and raise an error if CuPy isn't available.
                   If 'CPU' we force computation on NumPy (copying data if necessary).
- `force_type` : None | 'numpy' | 'cupy'. If provided, the returned array will be of the requested library.
                 If the requested type requires conversion it will be performed when possible.

Return:
- 1D array of length M containing the mean spectrum across axis 0.
- Type follows the input unless force_device or force_type requests a different device/type.

Notes:
- This file contains helper functions to move/convert arrays between NumPy and CuPy.
- The code avoids importing CuPy eagerly; it handles the case where CuPy is not installed.

"""

from typing import Optional

# We import numpy eagerly because it's required.
import numpy as np

# Try to import cupy lazily — not an error if it doesn't exist.
try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except Exception:
    cp = None  # type: ignore
    _CUPY_AVAILABLE = False


def _ensure_backend_from_force(force_device: Optional[str]):
    """Return the backend module (np or cp) according to force_device.

    / Retourne le module backend (np ou cp) selon force_device.

    Parameters
    ----------
    force_device : None | 'CPU' | 'GPU'

    Returns
    -------
    module
        numpy or cupy module

    Raises
    ------
    RuntimeError
        If force_device == 'GPU' but CuPy is not available.
    """
    if force_device is None:
        return None

    fd = str(force_device).upper()
    if fd == 'CPU':
        return np
    if fd == 'GPU':
        if not _CUPY_AVAILABLE:
            raise RuntimeError("CuPy is not available in this environment but force_device='GPU' was requested.")
        return cp
    raise ValueError("force_device must be None, 'CPU' or 'GPU'.")


def _to_device(array, target_backend):
    """Move/convert `array` to target_backend (np or cp).

    / Déplace / convertit `array` vers le backend cible (np ou cp).

    If the array is already on the requested backend, it is returned as-is.
    If a conversion is needed, a copy is performed.
    """
    # If target_backend is None => no conversion requested
    if target_backend is None:
        return array

    # Determine current backend
    is_cupy_array = _CUPY_AVAILABLE and isinstance(array, cp.ndarray)
    is_numpy_array = isinstance(array, np.ndarray)

    if target_backend is np:
        if is_numpy_array:
            return array
        if is_cupy_array:
            return cp.asnumpy(array)
        # If it's neither, try to convert via np.asarray
        return np.asarray(array)

    # target_backend is cp
    if target_backend is cp:
        if not _CUPY_AVAILABLE:
            raise RuntimeError("CuPy is not available in this environment.")
        if is_cupy_array:
            return array
        if is_numpy_array:
            return cp.asarray(array)
        return cp.asarray(np.asarray(array))

    raise ValueError("target_backend must be either numpy (np) or cupy (cp).")


def get_mean_spectrum(spectra, force_type: Optional[str] = None, force_device: Optional[str] = None):
    """Compute the mean spectrum (mean across axis 0) from a 2D array of spectra.

    English:
    - spectra: numpy.ndarray or cupy.ndarray of shape (N, M)
    - force_type: None | 'numpy' | 'cupy' -> forces returned array type
    - force_device: None | 'CPU' | 'GPU' -> forces computation device

    Français:
    - spectra : numpy.ndarray ou cupy.ndarray de forme (N, M)
    - force_type : None | 'numpy' | 'cupy' -> force le type de retour
    - force_device : None | 'CPU' | 'GPU' -> force le device de calcul

    Returns
    -------
    mean_spectrum : 1D array of length M (numpy or cupy array depending on inputs/flags)
    """

    # Validate input array-like and attempt to determine backend
    if spectra is None:
        raise ValueError("spectra must be a 2D numpy or cupy array, got None")

    # If force_device is provided, resolve the backend to use for computation
    backend_requested = _ensure_backend_from_force(force_device)

    # If force_device is None, prefer to use the backend of the input array when possible
    input_is_cupy = _CUPY_AVAILABLE and isinstance(spectra, cp.ndarray)
    input_is_numpy = isinstance(spectra, np.ndarray)

    # If no explicit backend requested, pick based on input
    if backend_requested is None:
        if input_is_cupy:
            backend = cp
        else:
            backend = np
    else:
        backend = backend_requested

    # Convert input to the chosen backend for computation
    spectra_on_backend = _to_device(spectra, backend)

    # Basic shape checks
    try:
        ndim = spectra_on_backend.ndim
    except Exception:
        # If the object doesn't have ndim, try to coerce to array
        spectra_on_backend = backend.asarray(spectra_on_backend)
        ndim = spectra_on_backend.ndim

    if ndim != 2:
        raise ValueError(f"spectra must be a 2D array with shape (N, M), got ndim={ndim}")

    # Compute mean across axis 0 (mean spectrum)
    # Use backend.mean to keep computation on the same device.
    mean_spec = spectra_on_backend.mean(axis=0)

    # Now consider force_type: user may want the result specifically as numpy or cupy
    if force_type is None:
        # Default: return whatever backend we computed on
        return mean_spec

    ft = str(force_type).lower()
    if ft == 'numpy':
        # Convert to numpy
        if _CUPY_AVAILABLE and isinstance(mean_spec, cp.ndarray):
            return cp.asnumpy(mean_spec)
        # If already numpy or convertible, ensure numpy
        return np.asarray(mean_spec)

    if ft == 'cupy':
        if not _CUPY_AVAILABLE:
            raise RuntimeError("force_type='cupy' requested but CuPy is not available in this environment.")
        if isinstance(mean_spec, cp.ndarray):
            return mean_spec
        return cp.asarray(np.asarray(mean_spec))

    raise ValueError("force_type must be None, 'numpy' or 'cupy'.")


# -------------------------
# Minimal usage examples / tests
# -------------------------
if __name__ == '__main__':
    # These examples demonstrate how the function behaves. They are not exhaustive tests.

    # Example 1: CPU / NumPy default
    data_np = np.random.random((10, 5)).astype(np.float32)
    m1 = get_mean_spectrum(data_np)
    print('m1 type:', type(m1), 'shape:', m1.shape)

    # Example 2: force CPU even if input is cupy (if cupy is available)
    if _CUPY_AVAILABLE:
        data_cp = cp.random.random((8, 3)).astype(cp.float32)
        # compute on GPU and return cupy
        m2 = get_mean_spectrum(data_cp)
        print('m2 type (GPU input):', type(m2), 'shape:', m2.shape)

        # force CPU
        m3 = get_mean_spectrum(data_cp, force_device='CPU')
        print('m3 type (forced CPU):', type(m3), 'shape:', m3.shape)

        # force return type numpy
        m4 = get_mean_spectrum(data_cp, force_type='numpy')
        print('m4 type (forced numpy):', type(m4), 'shape:', m4.shape)

    # Example 3: force GPU computation from numpy input (if cupy available)
    if _CUPY_AVAILABLE:
        m5 = get_mean_spectrum(data_np, force_device='GPU')
        print('m5 type (computed on GPU):', type(m5), 'shape:', m5.shape)

    print('Done examples.')


# -----------------------------------------------------------------------------
# Subsetting utilities
# -----------------------------------------------------------------------------

def pick_subset_by_distance(spectra, dist_func, tau, force_device: Optional[str] = None, force_type: Optional[str] = None):
    """Select a subset C of spectra from S based on distances to the mean spectrum.

    English:
    - spectra : numpy.ndarray or cupy.ndarray of shape (N, M)
    - dist_func: callable(S_i, S_mean) -> scalar distance. Should accept two 1D arrays and return a scalar.
                 The function will be called with arrays placed on the chosen device/backend.
    - tau : scalar threshold. Keep spectra where (Dmax - D) < tau
    - force_device : None | 'CPU' | 'GPU' — force computation device
    - force_type : None | 'numpy' | 'cupy' — force return array type

    Returns
    -------
    subset : 2D array containing the selected spectra (same ordering as original)
    indices : 1D numpy integer array with original indices of the selected spectra

    Français:
    - spectra : numpy.ndarray ou cupy.ndarray de forme (N, M)
    - dist_func : fonction callable(S_i, S_mean) -> scalaire. Doit accepter deux vecteurs 1D et retourner un scalaire.
                  La fonction sera appelée avec des arrays sur le backend choisi (GPU/CPU) lorsque possible.
    - tau : seuil scalaire. On conserve les spectres vérifiant (Dmax - D) < tau
    - force_device : None | 'CPU' | 'GPU' — force le device de calcul
    - force_type : None | 'numpy' | 'cupy' — force le type du tableau renvoyé

    Notes / Remarques:
    - Indices are always returned as a NumPy array of dtype int64 for interoperability.
    - If the provided dist_func fails on the chosen backend, the implementation will attempt
      to convert inputs to NumPy and retry once (this helps when dist_func is a pure-NumPy function).
    """

    # Resolve backend for computation
    backend_requested = _ensure_backend_from_force(force_device)

    # Decide computation backend: prefer input backend if no force
    input_is_cupy = _CUPY_AVAILABLE and isinstance(spectra, cp.ndarray)
    input_is_numpy = isinstance(spectra, np.ndarray)

    if backend_requested is None:
        backend = cp if input_is_cupy else np
    else:
        backend = backend_requested

    # Move spectra to chosen backend for computation
    spectra_be = _to_device(spectra, backend)

    # Ensure 2D
    if spectra_be.ndim != 2:
        raise ValueError(f"spectra must be 2D with shape (N, M), got ndim={spectra_be.ndim}")

    N = int(spectra_be.shape[0])

    # Compute mean spectrum using existing helper (keeps device consistent)
    mean_spec = get_mean_spectrum(spectra_be, force_type=None, force_device=( 'GPU' if backend is cp else 'CPU'))

    # Compute distances
    # We'll try to call dist_func with backend arrays. If it fails (TypeError, AttributeError, ValueError),
    # we convert to NumPy and retry once.

    distances = []
    use_numpy_retry = False
    for i in range(N):
        s = spectra_be[i]
        try:
            d = dist_func(s, mean_spec)
        except Exception:
            # Set flag to indicate we should rerun all distances in NumPy
            use_numpy_retry = True
            break
        distances.append(float(d))

    if use_numpy_retry:
        # Convert everything to NumPy and recompute distances
        spectra_cpu = _to_device(spectra_be, np)
        mean_cpu = _to_device(mean_spec, np)
        distances = [float(dist_func(spectra_cpu[i], mean_cpu)) for i in range(spectra_cpu.shape[0])]

    # Convert distances to numpy array for stable processing
    distances = np.asarray(distances, dtype=float)

    # Determine Dmax and selection mask
    Dmax = float(np.max(distances)) if distances.size > 0 else 0.0
    mask = (Dmax - distances) < float(tau)

    # Indices (in original ordering). Return as numpy int64 array for compatibility.
    indices = np.nonzero(mask)[0].astype(np.int64)

    # Gather subset — keep ordering as in original spectra
    # For return type of subset, obey force_type if requested; otherwise keep backend used for computation
    subset = spectra_be[indices.tolist(), :]

    if force_type is None:
        # If original input was NumPy but we computed on GPU and created a cupy subset,
        # convert subset back to numpy for consistency with input. Otherwise keep as-is.
        if input_is_numpy and _CUPY_AVAILABLE and isinstance(subset, cp.ndarray):
            subset = cp.asnumpy(subset)
        # If input was cupy but we computed on CPU and subset is numpy, convert back to cupy
        if input_is_cupy and isinstance(subset, np.ndarray) and _CUPY_AVAILABLE:
            subset = cp.asarray(subset)
    else:
        ft = str(force_type).lower()
        if ft == 'numpy':
            if _CUPY_AVAILABLE and isinstance(subset, cp.ndarray):
                subset = cp.asnumpy(subset)
            else:
                subset = np.asarray(subset)
        elif ft == 'cupy':
            if not _CUPY_AVAILABLE:
                raise RuntimeError("force_type='cupy' requested but CuPy is not available.")
            if isinstance(subset, np.ndarray):
                subset = cp.asarray(subset)
        else:
            raise ValueError("force_type must be None, 'numpy' or 'cupy'.")

    return subset, indices

# -----------------------------------------------------------------------------
# Band-wise selection utility
# -----------------------------------------------------------------------------

def pick_subset_by_bandwise_threshold(spectra, tau, force_device: Optional[str] = None, force_type: Optional[str] = None):
    """Select spectra by evaluating each spectral band independently.

    English:
    For each band k (column), compute the absolute distance between each spectrum's band value
    and the dataset mean at that band: D_i_k = |s_i[k] - mean[k]|.
    For band k compute Dmax_k = max_i D_i_k. Keep spectra for band k that satisfy
        (Dmax_k - D_i_k) < tau
    Do this for all bands and take the union of selected spectra across bands.

    Parameters
    ----------
    spectra : numpy.ndarray or cupy.ndarray of shape (N, M)
    tau : scalar threshold
    force_device : None | 'CPU' | 'GPU' (optional)
    force_type : None | 'numpy' | 'cupy' (optional)

    Returns
    -------
    subset : 2D array with selected spectra (order preserved from input)
    indices : 1D numpy int64 array of indices in the original spectra

    Français:
    Pour chaque bande k (colonne), on calcule la distance absolue entre la valeur de la bande
    dans chaque spectre et la moyenne de la bande sur l'ensemble: D_i_k = |s_i[k] - mean[k]|.
    On calcule Dmax_k = max_i D_i_k et on conserve les spectres vérifiant
        (Dmax_k - D_i_k) < tau
    On réalise l'union des indices sélectionnés pour toutes les bandes.

    Notes:
    - The function is vectorized to avoid Python loops over spectra; loops are over bands only.
    - Returns indices as a NumPy int64 array for interoperability.
    """

    # Resolve backend
    backend_requested = _ensure_backend_from_force(force_device)

    input_is_cupy = _CUPY_AVAILABLE and isinstance(spectra, cp.ndarray)
    input_is_numpy = isinstance(spectra, np.ndarray)

    if backend_requested is None:
        backend = cp if input_is_cupy else np
    else:
        backend = backend_requested

    # Move data to chosen backend
    spectra_be = _to_device(spectra, backend)

    if spectra_be.ndim != 2:
        raise ValueError(f"spectra must be 2D with shape (N, M), got ndim={spectra_be.ndim}")

    N, M = int(spectra_be.shape[0]), int(spectra_be.shape[1])

    # Compute mean spectrum on chosen backend
    mean_spec = get_mean_spectrum(spectra_be, force_type=None, force_device=('GPU' if backend is cp else 'CPU'))

    # Compute absolute differences: shape (N, M)
    # Uses broadcasting; stays on the chosen backend
    abs_diff = backend.abs(spectra_be - mean_spec)

    # For each band compute Dmax and selection mask
    # We'll compute Dmax per band using axis=0
    Dmax_per_band = abs_diff.max(axis=0)

    # Compute mask per band: (Dmax_k - D_i_k) < tau -> boolean matrix (N, M)
    # Then reduce across bands using any(axis=1) to get union of selections.
    # Note: ensure tau is a scalar of the backend's dtype
    tau_val = float(tau)
    # Broadcast Dmax_per_band to (N, M) via subtraction
    band_masks = (Dmax_per_band - abs_diff) < tau_val

    # Union across bands: keep spectrum i if any band selected it
    selected_mask = band_masks.any(axis=1)

    # Extract indices on chosen backend
    if backend is cp:
        # cupy.nonzero returns a tuple of 1D arrays
        inds_be = cp.nonzero(selected_mask)[0]
        # Convert to numpy for return
        indices = cp.asnumpy(inds_be).astype(np.int64)
    else:
        inds_np = np.nonzero(selected_mask)[0]
        indices = inds_np.astype(np.int64)

    # Build subset
    if indices.size == 0:
        # Empty selection
        subset = spectra_be[[] , :]
    else:
        subset = spectra_be[indices.tolist(), :]

    # Respect force_type or try to return consistent type with input
    if force_type is None:
        if input_is_numpy and _CUPY_AVAILABLE and isinstance(subset, cp.ndarray):
            subset = cp.asnumpy(subset)
        if input_is_cupy and isinstance(subset, np.ndarray) and _CUPY_AVAILABLE:
            subset = cp.asarray(subset)
    else:
        ft = str(force_type).lower()
        if ft == 'numpy':
            if _CUPY_AVAILABLE and isinstance(subset, cp.ndarray):
                subset = cp.asnumpy(subset)
            else:
                subset = np.asarray(subset)
        elif ft == 'cupy':
            if not _CUPY_AVAILABLE:
                raise RuntimeError("force_type='cupy' requested but CuPy is not available.")
            if isinstance(subset, np.ndarray):
                subset = cp.asarray(subset)
        else:
            raise ValueError("force_type must be None, 'numpy' or 'cupy'.")

    return subset, indices


# Large test to assess performance
if __name__ == '__main__':
    import time
    from distances import *

    print('--- pick_subset_by_bandwise_threshold performance test ---')

    # Generate a base set: 360 000 spectra with 50 bands (float32)
    N_TEST = 360_000
    M_BANDS = 50
    print(f'Generating dataset with N={N_TEST}, M={M_BANDS} (this may use substantial memory)')

    data_test = np.random.random((N_TEST, M_BANDS)).astype(np.float32)
    
    t0 = time.time()
    subset_test, inds_test = pick_subset_by_distance(data_test, dist_func= dist_Euclidienne, tau=0.1)
    t1 = time.time()

    print('Selection completed in %.2f s' % (t1 - t0))
    print('Selected', inds_test.size, 'spectra -> subset shape:', subset_test.shape)

    t0 = time.time()
    subset_test, inds_test = pick_subset_by_bandwise_threshold(data_test, tau=0.00001)
    t1 = time.time()

    print('Selection completed in %.2f s' % (t1 - t0))
    print('Selected', inds_test.size, 'spectra -> subset shape:', subset_test.shape)

    if _CUPY_AVAILABLE:
        # Also test on GPU if available (this will transfer data to GPU)
        data_gpu = cp.asarray(data_test)
        t0 = time.time()
        subset_gpu, inds_gpu = pick_subset_by_bandwise_threshold(data_gpu, tau=0.1)
        # ensure synchronization for timing when using GPU
        cp.cuda.Stream.null.synchronize()
        t1 = time.time()
        print('GPU selection completed in %.2f s' % (t1 - t0))
        print('Selected (gpu) ', inds_gpu.size, 'spectra -> subset type:', type(subset_gpu), 'shape:', subset_gpu.shape)

    print('Done performance test.')
