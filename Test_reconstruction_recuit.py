from Optimiseur import *
import numpy as np
import matplotlib.pyplot as plt
from tkinter import filedialog
import json
import os

# --- Chargement des données ---

# Définir la gamme de longueurs d'onde
wavelength = np.arange(380, 761, 1.0)  # de 380 à 760 nm

# Sélectionner le fichier cible
target_path = filedialog.askopenfilename(title="Sélectionnez le fichier Target")
target = resample_spectra(np.loadtxt(target_path).astype(np.double), 
                          definition=1.0, low_bound=380, high_bound=760)[0]

# Charger les spectres des LEDs
data = []
filepath_leds = filedialog.askopenfilenames(title="Sélectionnez les fichiers LED")
for filename in filepath_leds:
    spectrum = resample_spectra(np.loadtxt(filename).astype(np.double), 
                                definition=1.0, low_bound=380, high_bound=760)[0]
    data.append(spectrum)
data = np.array(data)  # data.shape = (nombre_de_LEDs, nombre_de_longueurs)

# --- Paramètres pour le recuit simulé ---

# Paramètres généraux
n_generations      = 10000         # nombre d'itérations par cycle
initial_temperature = 1.0          # température initiale
cooling_rate       = 0.998         # facteur de refroidissement (pas de convergence)
n_annealing_cycles = 25            # nombre de cycles de recuit
stop_if_stable     = False         # arrêt automatique en cas de stabilité
max_stable_generations = 500       # nombre d'itérations consécutives sans amélioration pour déclencher l'arrêt

# --- Configuration des métriques de distance ---

# Pour chaque métrique, on associe le tuple (fonction_distance, inversion, multi_valued)
metrics = {
    'Intersection': (dist_Intersection, True, False),
    'Manhattan':    (dist_Manhattan,    True, False),
    'Euclidienne':  (dist_Euclidienne,  True, False),
    'Chebyshev':    (dist_Chebyshev,    True, False),
    'SAM':          (dist_SAM,          True, False),
    'SGA':          (dist_SGA,          True, False),
    'SCA':          (dist_SCA,          True, False),
    'SID':          (dist_SID,          True, False),
    'KLPD':         (dist_KLPD,         True, True)
}

# Dictionnaires pour stocker les coefficients optimaux et l'historique des scores
sa_coeffs = {}
sa_scores = {}

# --- Exécution du recuit simulé pour chaque métrique ---

print("Démarrage du recuit simulé pour chaque métrique de distance...")
for key, (dist_func, inversion, multi) in metrics.items():
    print(f"Recuit simulé avec la métrique {key}...")
    coeff, scores = recuit_simuler(
        data, 
        target, 
        n_generations=n_generations,
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate,
        n_annealing_cycles=n_annealing_cycles,
        stop_if_stable=stop_if_stable,
        max_stable_generations=max_stable_generations,
        keep_scores=True,
        distances=[(dist_func, inversion, multi)]
    )
    sa_coeffs[key] = coeff
    sa_scores[key] = scores

# --- Calcul des spectres prédits à partir des coefficients optimaux ---

predicted = {}
for key in metrics.keys():
    # Chaque coefficient est un vecteur de dimension (nombre_de_LEDs,)
    # Le spectre prédit est la somme pondérée des spectres LED
    predicted[key] = np.sum(data * sa_coeffs[key][:, np.newaxis], axis=0)

# --- Affichage graphique des spectres prédits ---

line_width = 3
opacity = 0.4

for key in metrics.keys():
    plt.figure(figsize=(12, 8))
    plt.fill_between(wavelength, target, alpha=opacity, lw=line_width, label='Target')
    plt.fill_between(wavelength, predicted[key], lw=line_width, alpha=opacity, label=key)
    plt.xlabel('Longueur d\'onde (nm)')
    plt.ylabel('Energie (W)')
    plt.title(f"Comparaison du spectre pour la métrique {key}")
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# --- Affichage graphique de l'évolution des scores intermédiaires ---

# Liste des indicateurs enregistrés par recuit simulé
score_keys = ['Intersection', 'Manhattan', 'Euclidienne', 'Chebyshev', 
              'SAM', 'SGA', 'SCA', 'SID', 'KLPD 1', 'KLPD 2']

# Pour chaque type de score, comparer l'évolution pour les différents recuits simulés
for score_key in score_keys:
    
    for key in metrics.keys():
        # Récupérer la série de scores pour la métrique "score_key"
        # Certains runs peuvent s'arrêter plus tôt, d'où la longueur variable
        plt.figure(figsize=(12, 8))
        scores_list = sa_scores[key][score_key]
        X = np.arange(len(scores_list))
        plt.bar(X, scores_list, lw=line_width, alpha=opacity, label=key)
        plt.xlabel('Itération')
        plt.ylabel(score_key)
        plt.title(f"Evolution du score '{score_key}' pendant le recuit simulé")
        plt.legend(loc='best')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
