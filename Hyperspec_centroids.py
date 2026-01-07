import numpy as np
import time
import matplotlib.pyplot as plt
from tqdm import tqdm

try:
    import cupy as cp
    xp = cp
    using_gpu = True
except ImportError:
    xp = np
    using_gpu = False


def _flatten_image(image):
    """
    Transforme une image hyperspectrale 3D (H, W, B) en un tableau 2D (N, B) où N = H * W
    """
    h, w, b = image.shape
    return image.reshape((h * w, b))


def _compute_inertia(data, labels, centroids, distance_func, xp_module):
    """
    Calcule l'inertie comme la somme des distances entre chaque point et son centroïde assigné.
    """
    inertia = 0.0
    for i, centroid in enumerate(centroids):
        cluster_data = data[labels == i]
        if cluster_data.shape[0] == 0:
            continue
        dists = distance_func(cluster_data, centroid)
        inertia += xp_module.sum(dists)
    return float(inertia)


def _choose_k(data, distance_func, k_min=2, k_max=10, threshold=0.1, xp_module=xp, max_iter=100, debug = False):
    """
    Choix automatique du nombre de clusters (k) basé sur la diminution relative de l'inertie.
    Inclut un early stopping si la réduction d'inertie devient négligeable.
    """
    inertias = []
    if debug:
        print("\n[INFO] Début du choix automatique de k")
    for k in range(k_min, k_max + 1):
        t0 = time.time()
        centroids, labels = _kmedoids(data, k, distance_func, max_iter=max_iter, xp_module=xp_module)
        inertia = _compute_inertia(data, labels, centroids, distance_func, xp_module)
        inertias.append((k, inertia))
        t1 = time.time()

        if debug:
            print(f"[INFO] k={k}, inertia={inertia:.4f}, temps={t1 - t0:.2f}s")

        if k > k_min:
            prev = inertias[-2][1]
            drop = (prev - inertia) / prev
            if drop < threshold:
                if debug:
                    print(f"[INFO] Early stopping à k={k} (diminution relative < seuil de {threshold})")
                return k

    return k_max


def _kmedoids(data, k, distance_func, max_iter=100, xp_module=xp):
    """
    Implémentation modifiée : utilise le centroïde (moyenne) du cluster, et retourne le point le plus proche.
    """
    rng = xp_module.random.RandomState(0)
    n_samples = data.shape[0]
    indices = rng.choice(n_samples, size=k, replace=False)
    centers = data[indices]
    labels = xp_module.zeros(n_samples, dtype=int)

    for iteration in range(max_iter):
        # Assignation : chaque point au centroïde le plus proche
        dists = xp_module.stack([distance_func(data, c) for c in centers], axis=1)
        labels = xp_module.argmin(dists, axis=1)

        new_centers = []
        for i in tqdm(range(k)):
            cluster_data = data[labels == i]
            if cluster_data.shape[0] == 0:
                new_centers.append(data[rng.choice(n_samples)])
                continue
            centroid = xp_module.mean(cluster_data, axis=0)
            dists = distance_func(cluster_data, centroid)
            closest_idx = xp_module.argmin(dists)
            new_centers.append(cluster_data[closest_idx])

        new_centers = xp_module.stack(new_centers, axis=0)
        if xp_module.allclose(centers, new_centers):
            break
        centers = new_centers

    return centers, labels


def extract_representative_spectra(image, distance_func, k_min=2, k_max=10, threshold=0.1, max_iter=100, debug = False):
    """
    Fonction principale pour extraire des spectres représentatifs d'une image hyperspectrale.

    Paramètres :
    - image : tableau 3D (H, W, B)
    - distance_func : fonction prenant (data, spectrum) et retournant des distances
    - k_min, k_max : bornes du nombre de clusters
    - threshold : seuil de diminution relative de l'inertie
    - max_iter : nombre maximal d'itérations pour k-medoids

    Retourne :
    - medoids : (k, B) spectres représentatifs
    - labels_image : (H, W) image des clusters pour visualisation
    - labels : (H*W,) labels plats pour chaque pixel
    """
    t_global = time.time()

    if using_gpu and isinstance(image, np.ndarray):
        image = cp.asarray(image)
    elif not using_gpu and isinstance(image, xp.ndarray) and xp is not np:
        image = xp.asnumpy(image)

    h, w, _ = image.shape
    data = _flatten_image(image)

    k = _choose_k(data, distance_func, k_min=k_min, k_max=k_max, threshold=threshold, xp_module=xp, max_iter=max_iter)

    if debug:
        print(f"[INFO] Exécution finale de k-médoïdes avec k={k}")
    t0 = time.time()
    medoids, labels = _kmedoids(data, k, distance_func, max_iter=max_iter, xp_module=xp)
    t1 = time.time()
    if debug:
        print(f"[INFO] Temps pour k-médoïdes final : {t1 - t0:.2f}s")

    if using_gpu:
        medoids = cp.asnumpy(medoids)

    t_end = time.time()
    if debug:
        print(f"[INFO] Temps total pour l'extraction des spectres : {t_end - t_global:.2f}s")

    return medoids


# Exemple de fonction de distance SAM (à passer en argument) :
def sam_distance(data, reference):
    dot = xp.sum(data * reference, axis=-1)
    norm_data = xp.linalg.norm(data, axis=-1)
    norm_ref = xp.linalg.norm(reference)
    cos_theta = dot / (norm_data * norm_ref + 1e-10)
    return xp.arccos(xp.clip(cos_theta, -1.0, 1.0))

def klpd_distance(data, reference):
    data = xp.where(data == 0, 1e-9, data)
    reference = xp.where(reference == 0, 1e-9, reference)

    k1 = xp.sum(data, axis=-1)
    k2 = xp.sum(reference, axis=-1)

    ep = 1e-6
    if data.ndim > 1:
        N1 = (data / k1[:, np.newaxis]) + ep
    else:
        N1 = (data / k1) + ep

    if reference.ndim > 1:
        N2 = (reference / k2[:, np.newaxis]) + ep
    else:
        N2 = (reference / k2) + ep

    min_val = 1e-12
    ratio_N = xp.clip(N1 / N2, min_val, None)
    ratio_N_inv = xp.clip(N2 / N1, min_val, None)
    ratio_k = xp.clip(k1 / k2, min_val, None)

    p1 = N1 * xp.log(ratio_N)
    p2 = N2 * xp.log(ratio_N_inv)

    G = k1 * xp.sum(p1, axis=-1) + k2 * np.sum(p2, axis=-1)
    W = (k1 - k2) * xp.log(ratio_k)

    return G + W

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from tkinter import filedialog as fd
    from loader import open_tiff_file
    import os
    from tqdm import tqdm

    dataset_path = fd.askdirectory(title="Select dataset directory")

    t0 = time.time()

    rep_spectras = []

    for i, file in tqdm( enumerate(os.listdir(dataset_path) )):
        if file.lower().endswith(".tiff") or file.lower().endswith(".tif"):
            file_path = os.path.join(dataset_path, file)
            __, hsi_cube = open_tiff_file(file_path)  # (H, W, 80)
            medoids = extract_representative_spectra(hsi_cube, klpd_distance, k_min=1, k_max=12, threshold=0.05)
            rep_spectras.append(medoids)

    t1 = time.time()
    print(f"[INFO] Temps total pour l'extraction des spectres : {t1 - t0:.2f}s")

    results = np.vstack(rep_spectras)
    
    np.save(fd.asksaveasfilename(), results)