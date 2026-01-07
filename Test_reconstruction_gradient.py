from Optimiseur import *
import numpy as np
import matplotlib.pyplot as plt
from tkinter import filedialog

# --- Chargement des données ---

# Définir la gamme de longueurs d'onde (en nm)
wavelength = np.arange(380, 761, 1.0)

# Sélection du fichier cible
target_path = filedialog.askopenfilename(title="Sélectionnez le fichier Target")
target = resample_spectra(
    np.loadtxt(target_path).astype(np.double),
    definition=1.0, low_bound=380, high_bound=760
)[0]

# Chargement des spectres des LEDs
data = []
led_paths = filedialog.askopenfilenames(title="Sélectionnez les fichiers LED")
for filename in led_paths:
    spectrum = resample_spectra(
        np.loadtxt(filename).astype(np.double),
        definition=1.0, low_bound=380, high_bound=760
    )[0]
    data.append(spectrum)
data = np.array(data)  # data.shape = (nombre_de_LEDs, nombre_de_longueurs)

# --- Paramètres pour la descente de gradients ---

n_iterations = 500             # Nombre d'itérations de la descente
step_size = 1.0                # Valeur du pas (learning rate)
stop_if_stable = False         # Arrêt anticipé en cas de stabilité
max_stable_iterations = 10     # Nombre d'itérations consécutives sans amélioration
keep_scores = True             # Sauvegarde de l'historique des scores

# --- Configuration des métriques de distance ---

# Pour chaque métrique, on associe un tuple (fonction_distance, inversion, multi_valeur)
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
gd_coeffs = {}
gd_scores = {}

# --- Exécution de la descente de gradients pour chaque métrique ---

print("Démarrage de la descente de gradients pour chaque métrique...")
for key, (dist_func, inversion, multi) in metrics.items():
    print(f"Descente de gradients avec la métrique {key}...")
    coeff, scores = descente_gradient(
        data, 
        target, 
        n_iterations=n_iterations, 
        step_size=step_size,
        stop_if_stable=stop_if_stable, 
        max_stable_iterations=max_stable_iterations,
        keep_scores=keep_scores,
        distances=[(dist_func, inversion, multi)]
    )
    gd_coeffs[key] = coeff
    gd_scores[key] = scores

# --- Calcul des spectres prédits à partir des coefficients optimaux ---

predicted = {}
for key in metrics.keys():
    # Le spectre prédit est la somme pondérée des spectres LED
    predicted[key] = np.sum(data * gd_coeffs[key][:, np.newaxis], axis=0)

# --- Affichage graphique des spectres prédits vs Target ---

line_width = 3
opacity = 0.4

for key in metrics.keys():
    plt.figure(figsize=(12, 8))
    plt.fill_between(wavelength, target, alpha=opacity, lw=line_width, label='Target')
    plt.fill_between(wavelength, predicted[key], alpha=opacity, lw=line_width, label=key)
    plt.xlabel("Longueur d'onde (nm)")
    plt.ylabel("Énergie (W)")
    plt.title(f"Spectre prédit vs Target - Descente de gradients ({key})")
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# --- Affichage graphique de l'évolution des scores intermédiaires ---

# Liste des indicateurs enregistrés par la descente de gradients
score_keys = ['Intersection', 'Manhattan', 'Euclidienne', 'Chebyshev', 
              'SAM', 'SGA', 'SCA', 'SID', 'KLPD 1', 'KLPD 2']

for score_key in score_keys:
    plt.figure(figsize=(12, 8))
    for key in metrics.keys():
        plt.plot(gd_scores[key][score_key], lw=line_width, alpha=opacity, label=key)
    plt.xlabel("Itération")
    plt.ylabel(score_key)
    plt.title(f"Évolution du score {score_key} - Descente de gradients")
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
