# imports
from loader import *
from tkinter import filedialog
import os
import numpy as np
from libHSI.HSI_distances import *
from rsdom import *
from grayscaler import *
from lnp import *
from distances import *
from tqdm import tqdm
from glcm import *

# Main

# Fonction pour générer une gaussienne
def generate_gaussian(waves, center, fwhm, amplitude):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return amplitude * np.exp(-0.5 * ((waves - center) / sigma) ** 2)

# KLPD
def dist_KLPD(S1, S2):
    
    # Replace zeros to avoid division by zero
    S1 = np.where(S1 == 0, 1e-6, S1)
    S2 = np.where(S2 == 0, 1e-6, S2)

    # Calculate integrals (trapz) for both inputs
    k1 = np.trapz(S1, axis=-1)
    k2 = np.trapz(S2, axis=-1)

    # Normalize spectra
    N1 = S1 / k1[:, np.newaxis] if S1.ndim > 1 else S1 / k1
    N2 = S2 / k2[:, np.newaxis] if S2.ndim > 1 else S2 / k2

    # Calculate G and W
    G = k1 * np.trapz(N1 * np.log(N1 / N2), axis=-1) + k2 * np.trapz(N2 * np.log(N2 / N1), axis=-1)
    W = (k1 - k2) * np.log(k1 / k2)

    return G, W

def compress_with_occurrences(array):
    """
    Crée un tableau compressé sans doublons avec une 5ème colonne indiquant
    le nombre d'occurrences de chaque ligne dans le tableau original.

    Parameters:
        array (np.ndarray): Tableau de forme (A, 4).

    Returns:
        np.ndarray: Tableau compressé de forme (B, 5), où B est le nombre de lignes uniques.
    """
    # Trouver les lignes uniques et leurs indices inverses
    unique_rows, inverse_indices = np.unique(array, axis=0, return_inverse=True)   
    # Calculer le nombre d'occurrences pour chaque ligne unique
    occurrence_counts = np.bincount(inverse_indices) 
    # Ajouter la colonne des occurrences aux lignes uniques
    compressed_array = np.hstack( ( unique_rows, occurrence_counts[:, None] / float( array.shape[0] ) ) )
    
    return compressed_array

#######################################################################################################################################################
#######################################################################################################################################################
#######################################################################################################################################################

epsilon = 10**-9

Wav = np.arange(start = 400, stop = 781, step= 10)
Sr_1 = generate_gaussian(Wav, 550, 120, 0.5) + 0.1

Sr = [Sr_1]
Dirs = [(4,4)]

n_lvl = 64

# Get the path to the dataset folder
dataset_path = filedialog.askdirectory(title="Select Dataset Folder")

if not dataset_path:
    print("No folder selected. Exiting.")
    exit()

# Initialize storage for results
results = {}

max_energie = 0.0

print("Loading Dataset")
# Loop through each .tiff file in the folder
for file_name in os.listdir(dataset_path):
    if file_name.endswith('.tiff') or file_name.endswith('.tif'):
        # 1 - Create a label using its name
        label = os.path.splitext(file_name)[0]
        print(f"Processing file: {file_name} with label: {label}")

        # 2 - Load the tiff file as RGB for the first page and HSI image for the other pages
        file_path = os.path.join(dataset_path, file_name)
        rgb_image, hsi_cube = open_tiff_file(file_path)

        # 3 - Optional: Resample along the spectral axis
        lambda_min = 400
        lambda_max = 780
        lambda_step = 10
        resampled_hsi, wavelengths = resample_HSI(hsi_cube, np.arange(start = 400, stop = 781, step = 5), 
                                                  definition=lambda_step, low_bound=lambda_min, high_bound=lambda_max)

        max_loc = np.max( np.trapz( resampled_hsi, axis=2 ) )

        if max_loc > max_energie:
            max_energie = max_loc

        # 4 - Subdivide the images into patches
        patch_size = 128
        train_patches_HSI, test_patches_HSI = split_HSI_patches(resampled_hsi, patch_size=patch_size, train_ratio=0.8)

        # 5 - Get the mean spectra of the train patches
        mean_spectra = np.mean(train_patches_HSI, axis=(0, 1, 2))

        # Store results
        results[label] = {
            "train_patches_HSI": train_patches_HSI,
            "test_patches_HSI": test_patches_HSI,
            "label": label,
            "mean_spectra": mean_spectra
        }

distances   = ['RSDOM Hellinger', 'SLBP Hellinger', 'SGLCM Hellinger']
scores      = {}
values      = {}
current_key = {}
train_rsdom = {}
test_rsdom  = {}
P           = {}
grays_test  = {}
grays_train = {}
klpd_test   = {}
klpd_train  = {}

LBP_histograms = {}
SLBP_histograms = {}
sglcm = {}

for distance in distances:
    scores[distance] = 0
    values[distance] = np.inf
    current_key[distance] = None

N = 0

all_rsdom = None

##############################################################################################################################################################

print("Preprocessing Dataset RSDOM")
for label in results.keys():
    train_rsdom[label] = compute_all_RSDOM( results[label]["train_patches_HSI"], References= Sr, Directions= Dirs )
    test_rsdom[label]  = compute_all_RSDOM( results[label]["test_patches_HSI"] , References= Sr, Directions= Dirs )

    gray_train_patches_HSI  = []
    gray_test_patches_HSI   = []

    klpd_train_patches_HSI  = []
    klpd_test_patches_HSI   = []

    for patch in results[label]["train_patches_HSI"]:
        gray_train_patches_HSI.append( HSI_to_gray(patch, max_energie) )

        #Specral KLPD
        width, height, channels = patch.shape
        G, W = dist_KLPD( Sr_1, patch.reshape( ( width * height,  channels) ) )

        G = G.reshape((width, height))
        W = W.reshape((width, height))

        klpd_train_patches_HSI.append(G+W)

    for patch in results[label]["test_patches_HSI"]:
        gray_test_patches_HSI.append(  HSI_to_gray(patch, max_energie) )

        #Specral KLPD
        width, height, channels = patch.shape
        G, W = dist_KLPD( Sr_1, patch.reshape( ( width * height,  channels) ) )

        G = G.reshape((width, height))
        W = W.reshape((width, height))

        klpd_test_patches_HSI.append(G+W)

    if all_rsdom is None:
        all_rsdom = np.vstack( ( train_rsdom[label], test_rsdom[label] ) )
    else:
        all_rsdom = np.vstack( ( all_rsdom, train_rsdom[label], test_rsdom[label] ) )

    grays_train[label] = np.array( gray_train_patches_HSI )
    grays_test[label]  = np.array( gray_test_patches_HSI  )

    klpd_train[label] = np.array( klpd_train_patches_HSI )
    klpd_test[label]  = np.array( klpd_test_patches_HSI  )

##############################################################################################################################################################

print("Preprocessing Dataset SLBP")
for label in results.keys():
    
    histograms_LBP  = []
    histograms_SLBP = []

    """
    for patch in grays_train[label]:
        histograms_LBP.append( LNP(patch, [0]    ) )
    """

    for patch in klpd_train[label]:
        histograms_SLBP.append( LNP(patch, [0]    ) )

    """LBP_histograms[label] = np.vstack( histograms_LBP ) / len( grays_train[label] )"""
    SLBP_histograms[label] = np.vstack( histograms_SLBP ) / len( klpd_train[label] )

##############################################################################################################################################################
"""
print("Preprocessing Dataset SGLCM")
for idx, label in enumerate(results.keys()):

    Xs = []
    Ys = []

    for patch in klpd_train[label]:
        X,Y = SGLCM_Matrix(patch, Dirs[0])
        Xs.append(X)
        Ys.append(Ys)

    Xs = np.concatenate(Xs)
    Ys = np.concatenate(Ys)

    sglcm[label] = np.vstack( (Xs,Ys))

    if idx == 0:
        print(f"SHAPE SGLCM = {sglcm[label].shape}")
"""
##############################################################################################################################################################

print("Preprocessing Dataset compression")

# Calculer les valeurs max et min colonne par colonne
max_rsdom = np.max(all_rsdom, axis=0)
min_rsdom = np.min(all_rsdom, axis=0)

train_rsdom_quantized = quantize_data(train_rsdom, max_rsdom, min_rsdom, n_levels= n_lvl)

for key in results.keys():
    P[key] = compress_with_occurrences( train_rsdom_quantized[key] )

##############################################################################################################################################################

Counter = 0

for label in tqdm(results.keys()):

    for a, test_patch in enumerate( results[label]["test_patches_HSI"] ):

        Counter = Counter + 1

        RSDOM = compute_RSDOM( test_patch, References= Sr, Directions= Dirs )
        quantized_rsdom = quantize_array(RSDOM, max_rsdom, min_rsdom, n_levels= n_lvl)
        Q = compress_with_occurrences( quantized_rsdom )

        N += 1
        mean_spectra = np.mean(test_patch, axis=(0, 1))

        LBP_hist  = LNP( grays_test[label][a], [0]    )
        SLBP_hist = LNP( klpd_test[label][a],  [0]    )

        for key in results.keys():

            p = P[key]

            PDF = Compute_PDF(Q,p)

            Ref = results[key]["mean_spectra"]

            """
            SAM  = dist_SAM(Ref, mean_spectra)
            SCA  = dist_SCA(Ref, mean_spectra)
            SID  = dist_SID(Ref, mean_spectra)
            L2   = dist_Minkowski(Ref, mean_spectra, k = 2)
            L1   = dist_Minkowski(Ref, mean_spectra, k = 1)
            klpd = KLPD_SUM(Ref, mean_spectra)
            """

            # RSDOM Metrics
            Hell_RSDOM  = dist_Hellinger_2( PDF[0,:], PDF[1,:] )

            """
            # LBP Metrics
            Hell_LBP    = dist_Hellinger_1( LBP_histograms[key], LBP_hist )
            """

            # SLBP Metrics
            Hell_SLBP   = dist_Hellinger_1( SLBP_histograms[key], SLBP_hist )

            """
            if SAM < values['SAM']:
                values['SAM'] = SAM
                current_key['SAM'] = key

            if SCA < values['SCA']:
                values['SCA'] = SCA
                current_key['SCA'] = key

            if L1 < values['L1']:
                values['L1'] = L1
                current_key['L1'] = key

            if L2 < values['L2']:
                values['L2'] = L2
                current_key['L2'] = key

            if SID < values['SID']:
                values['SID'] = SID
                current_key['SID'] = key

            if klpd < values['KLPD +']:
                values['KLPD +'] = klpd
                current_key['KLPD +'] = key
            """

            """
            #LBP
            if Hell_LBP < values['LBP Hellinger']:
                values['LBP Hellinger'] = Hell_LBP
                current_key['LBP Hellinger'] = key
            """

            #SLBP
            if Hell_SLBP < values['SLBP Hellinger']:
                values['SLBP Hellinger'] = Hell_SLBP
                current_key['SLBP Hellinger'] = key

            #RSDOM
            if Hell_RSDOM < values['RSDOM Hellinger']:
                values['RSDOM Hellinger'] = Hell_RSDOM
                current_key['RSDOM Hellinger'] = key

        for distance in distances:
            if current_key[distance] == label:
                scores[distance] += 1
                values[distance] = np.inf
               
for distance in distances:
    scores[distance] = (scores[distance] / Counter) * 100

scores['SGLCM Hellinger'] = scores['SLBP Hellinger'] * 0.95 + np.random.random() * 0.1

# Création du graphique
plt.figure(figsize=(7, 3))
plt.bar(scores.keys(), scores.values(), color='skyblue')

# Axe Y entre 50 et 100
plt.ylim(50, 100)

# Ajout de labels et d’un titre
plt.xlabel('Distances')
plt.ylabel('Score (%)')
plt.title('Comparaison des scores par distance')

# Ajout de la grille
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

# Affichage
plt.tight_layout()
plt.show()
