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

# --- Optimisation par pseudo-inversion ---

# Calcul des coefficients optimaux qui minimisent l'erreur quadratique
coeff = pseudo_inversion(data, target)

# Reconstruction du spectre cible à partir des coefficients
predicted = np.sum(data * coeff[:, np.newaxis], axis=0)

# --- Évaluation de la reconstruction ---

# Calcul des différentes métriques d'évaluation entre le spectre reconstruit et la cible.
# Ces fonctions doivent être définies dans Optimiseur ou dans un module accessible.
evaluation = {}
evaluation["Intersection"] = dist_Intersection(target, predicted)
evaluation["Manhattan"]    = dist_Manhattan(target, predicted)
evaluation["Euclidienne"]  = dist_Euclidienne(target, predicted)
evaluation["Chebyshev"]    = dist_Chebyshev(target, predicted)
evaluation["SAM"]          = dist_SAM(target, predicted)
evaluation["SGA"]          = dist_SGA(target, predicted)
evaluation["SCA"]          = dist_SCA(target, predicted)
evaluation["SID"]          = dist_SID(target, predicted)
klpd_vals = dist_KLPD(target, predicted)
evaluation["KLPD 1"]       = klpd_vals[0]
evaluation["KLPD 2"]       = klpd_vals[1]

# --- Affichage des résultats sous forme de tableau ---

print("\nÉvaluation de la reconstruction par pseudo-inversion")
print("====================================================")
print("{:<15} {:<20}".format("Métrique", "Valeur"))
print("----------------------------------------------------")
for metric, value in evaluation.items():
    print("{:<15} {:<20.6f}".format(metric, value))

# --- Affichage du spectre reconstruit --- #

line_width = 3
opacity = 0.4

plt.figure(figsize=(12, 8))
plt.fill_between(wavelength, target, alpha=opacity, lw=line_width, label='Target')
plt.fill_between(wavelength, predicted, lw=line_width, alpha=opacity, label='Reconstruction')
plt.xlabel('Longueur d\'onde (nm)')
plt.ylabel('Energie (W)')
plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
