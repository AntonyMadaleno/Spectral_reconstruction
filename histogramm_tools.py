import numpy as np

def compute_joint_histograms(descriptors, bins_count = 16, normalize = True):
    """
    Calcule des histogrammes 4D (corrélés) pour une liste de descripteurs.
    
    Parameters
    ----------
    descriptors : list of np.ndarray
        Liste de N descripteurs, chacun de shape (4, 16384), 
        avec valeurs entières entre 0 et 15 inclus.
    
    Returns
    -------
    histograms : list of np.ndarray
        Liste de N histogrammes, chacun de shape (16, 16, 16, 16).
    """
    ndim = descriptors[0].shape[0]
    histograms = []
    bins = [np.arange(bins_count + 1)] * ndim  # bornes pour chaque dimension (0 à 16)
    
    for desc in descriptors:
        # Transposer pour avoir shape (N, M)
        data = desc.T
        
        # Calcul histogramme MD
        hist, _ = np.histogramdd(data, bins=bins)
        
        if normalize:
            histograms.append(hist.astype(float) / np.max(hist.astype(float)))
        else:
            histograms.append(hist.astype(int))

    return histograms

def compute_stacked_histograms(descriptors, bins_count=16, normalize=True):
    """
    Calcule des histogrammes 4D empilés (non joints) pour une liste de descripteurs.
    Chaque dimension est indépendante et placée sur un axe du tenseur 4D.

    Parameters
    ----------
    descriptors : list of np.ndarray
        Liste de N descripteurs, chacun de shape (4, 16384),
        avec valeurs entières entre 0 et 15 inclus.
    bins_count : int, optional
        Nombre de bins par dimension (par défaut 16).
    normalize : bool, optional
        Si True, normalise chaque histogramme par son maximum.

    Returns
    -------
    histograms : list of np.ndarray
        Liste de N histogrammes empilés, chacun de shape (16, 16, 16, 16).
    """
    ndim = descriptors[0].shape[0]
    histograms = []

    for desc in descriptors:
        # Créer un tenseur 4D vide
        hist = np.zeros((bins_count,) * ndim, dtype=float)

        # Calcul d'un histogramme 1D pour chaque dimension
        for i in range(ndim):
            h, _ = np.histogram(desc[i, :], bins=np.arange(bins_count + 1))
            
            # Normalisation individuelle
            if normalize and np.max(h) != 0:
                h = h / np.max(h)

            # Insérer l'histogramme sur la diagonale correspondant à la dimension i
            # Ex : pour la première dimension -> hist[:,0,0,0] = h
            idx = [slice(None)] + [0]*(ndim-1)
            idx = idx[-i:] + idx[:-i]  # rotation de l'indexation
            hist[tuple(idx)] = h

        histograms.append(hist)

    return histograms

def compute_marginal_histograms(descriptors, bins_count=16, normalize=True):
    """
    Calcule des histogrammes 4D marginaux (non corrélés) pour une liste de descripteurs.

    Parameters
    ----------
    descriptors : list of np.ndarray
        Liste de N descripteurs, chacun de shape (4, 16384),
        avec valeurs entières entre 0 et 15 inclus.
    bins_count : int, optional
        Nombre de bins par dimension (par défaut 16).
    normalize : bool, optional
        Si True, normalise chaque histogramme par son maximum.

    Returns
    -------
    histograms : list of np.ndarray
        Liste de N histogrammes, chacun de shape (16, 16, 16, 16),
        mais construits à partir des distributions marginales
        (produit tensoriel des histogrammes 1D de chaque dimension).
    """
    ndim = descriptors[0].shape[0]
    histograms = []

    for desc in descriptors:
        # Calcul d'un histogramme 1D pour chaque dimension
        marginals = []
        for i in range(ndim):
            h, _ = np.histogram(desc[i, :], bins=np.arange(bins_count + 1))
            marginals.append(h.astype(float))

        # Produit tensoriel des distributions marginales
        hist = marginals[0]
        for i in range(1, ndim):
            hist = np.multiply.outer(hist, marginals[i])

        # Normalisation si demandée
        if normalize:
            hist = hist / np.max(hist) if np.max(hist) != 0 else hist

        histograms.append(hist)

    return histograms