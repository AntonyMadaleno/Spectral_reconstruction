from Optimiseur import *
from tkinter import filedialog
import json
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from tqdm import tqdm
from matplotlib import rc
from mpl_toolkits.mplot3d import Axes3D  # Needed for 3D plotting
from matplotlib import cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes



rc('font', size=15)          # Default text size
rc('axes', titlesize=20)     # Title font size
rc('axes', labelsize=15)     # Axis label font size
rc('xtick', labelsize=12)    # X-tick label font size
rc('ytick', labelsize=12)    # Y-tick label font size
rc('legend', fontsize=12)    # Legend font size

# Define parameters for wavelengths and data
wavelength = np.arange(380, 761, 1.0)  # Wavelength range [380, 760] with step 10

# Load LEDs
data = []

# Extract LED
filepath_leds = filedialog.askopenfilenames(title="Load LEDs")

for filename in filepath_leds:
    data.append( resample_spectra( np.loadtxt(filename).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760 )[0] )

data = np.array(data)

# Extract Target
target_path = filedialog.askopenfilename()
target = resample_spectra( np.loadtxt(target_path).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760)[0]

# =======================================================
# Figure 0 : Affiche les spectre des LED et le spectre cible
# =======================================================

# Créer une figure et un axe explicitement
fig, ax = plt.subplots(figsize=(7, 3))

# Courbe cible en noir
ax.plot(wavelength, target, color='black', lw=2, label="Target")

# Tracer les spectres des LED
colors = ['red', 'blue']
for idx in range(data.shape[0]):
    peak_wl = wavelength[np.argmax(data[idx, :])]
    ax.plot(wavelength, data[idx, :], color=colors[idx], lw=2, alpha=0.5,
            label=f"LED {peak_wl:.0f} nm")

xmin, xmax = 500, 625
# Étiquettes et légende
ax.set_xlim(xmin, xmax)
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Intensity")
ax.legend(loc='right')

# Mise en page propre
fig.tight_layout()
plt.show()

##########################################################################################################################################################################

distances   = [dist_SAM, dist_Euclidienne, KLPD_Energy, KLPD_Shape, KLPD_SUM, dist_SID]
keys        = ['SAM', 'Euclide', 'KLPD Energy', 'KLPD Shape', 'KLPD Sum', "SID"]

def generate_distinct_colors(n):
    return [mcolors.hsv_to_rgb((i / n, 1.0, 1.0)) for i in range(n)]

# Convert to hex
colors = [mcolors.to_hex(rgb) for rgb in generate_distinct_colors(len(keys))]

results = {}
X = 100
##########################################################################################################################################################################

# Crée les indices i et j sous forme de grilles 2D
i_indices, j_indices = np.meshgrid(np.arange(1, X + 1), np.arange(1, X + 1), indexing='ij')

# Normalise directement sans boucle
K_array = np.stack((i_indices, j_indices), axis=2) / X  # shape (X, X, 2)

# Pré-calculer toutes les combinaisons linéaires entre data et K_array[:, :, 0/1]
# Cela va dépendre de la taille de `data`, supposons: data.shape = (2, 381)

# Vectorisation possible si data.shape = (2, 381)
data = np.asarray(data)  # just in case
target = np.asarray(target)

# On reshape data pour le broadcasting : (1, 1, 2, 381)
data_exp = data[np.newaxis, np.newaxis, :, :]

# On reshape K_array pour le broadcasting : (X, X, 2, 1)
K_exp = K_array[:, :, :, np.newaxis]

# Multiplie (X, X, 2, 1) * (1, 1, 2, 381) -> (X, X, 2, 381)
weighted_data = K_exp * data_exp

# Somme sur l'axe 2 (somme pondérée des 2 canaux) -> (X, X, 381)
rec_all = np.sum(weighted_data, axis=2)

for idx, key in enumerate(keys):

    # Prépare les résultats
    result = np.zeros((X, X))

    # Calcul des distances
    for i in tqdm(range(X)):
        for j in range(X):
            result[i, j] = distances[idx](rec_all[i, j], target)

    results[key] = result

##########################################################################################################################################################################

step = max(1, X // 10)

# =======================================================
# Figure 1 (3D) : Distance surfaces with minimum markers
# =======================================================

x_vals = np.arange(0, X)
y_vals = np.arange(0, X)
X_mesh, Y_mesh = np.meshgrid(x_vals, y_vals)

reconstructions = []

for idx, key in enumerate(keys):
    result = results[key]

    # Crée figure et axes
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(1, 1, 1, projection='3d')

    # Surface 3D
    norm = plt.Normalize(vmin=result.min(), vmax=result.max())  # Normalisation pour le cmap
    colors_surf = cm.inferno(norm(result))
    surf = ax.plot_surface(X_mesh, Y_mesh, result, facecolors=colors_surf,
                           edgecolor='none', antialiased=True)

    # Vue 3D : élévation et azimut
    ax.view_init(elev=30, azim=-140)

    # Marqueur du minimum
    min_i, min_j = np.unravel_index(np.argmin(result), result.shape)
    min_val = result[min_i, min_j]
    ax.scatter(min_j, min_i, min_val, c=colors[idx], marker='D', s=50,
               edgecolors='white', label='Minimum')

    # Axes labels
    ax.set_xlabel(r"LED Coef 1 ($10^{-2}$)")
    ax.set_ylabel(r"LED Coef 2 ($10^{-2}$)")
    ax.set_zlabel("Distance")
    ax.legend(loc='upper right')

    # Ajout d'une colorbar classique via mappable
    mappable = cm.ScalarMappable(norm=norm, cmap='inferno')
    mappable.set_array(result)  # Nécessaire pour que la colorbar affiche les bonnes valeurs

    cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1, orientation='horizontal')
    cbar.set_label("Distance")

    reconstructions.append((key, rec_all[min_i, min_j]))

    plt.tight_layout()
    plt.show()

# =======================================================
# Figure 2 : Reconstructions versus target (full-width plot)
# =======================================================
fig2, ax_rec = plt.subplots(figsize=(12, 3), constrained_layout=True)

# Plot the target spectrum
ax_rec.plot(wavelength, target, label="Target", color='black', linewidth=2)

# Plot each reconstruction with a dashed line
for idx, (key, reco) in enumerate(reconstructions):
    ax_rec.plot(wavelength, reco, linestyle='--', color=colors[idx], label=key)

ax_rec.set_xlim(xmin, xmax)
ax_rec.set_xlabel("Wavelength (nm)")
ax_rec.set_ylabel("Intensity")
ax_rec.legend(loc='right')
ax_rec.grid(True)

plt.suptitle("Reconstructions", fontsize=18)
plt.show()

# =======================================================
# Figure 3 : KLPD Shape & Energy comparison (Bar charts)
# =======================================================
dists = {}

for idx, (key, reco) in enumerate(reconstructions):
    dists[key] = KLPD(target, reco)

# Chemin de sauvegarde (à adapter selon ton besoin)
save_path = filedialog.asksaveasfilename(title="Latex Table")

# Liste des noms de méthode (en-têtes de colonne)
methods = list(dists.keys())

# Récupère les valeurs shape et energy
shape_values = [dists[m][0] for m in methods]
energy_values = [dists[m][1] for m in methods]

# Fonction d'affichage formatée sans décimales, conversion en 'k' si >= 1000
def format_val(v):
    return f"{int(round(v / 1000))}k" if v >= 1000 else f"{int(round(v))}"

# Prépare les lignes LaTeX
lines = []

# Ligne d'en-tête
header = ['\\begin{tabular}{l' + "c" * len(methods) + "}"]
header.append(" & " + " & ".join(methods) + " \\")
header.append("\\hline")

# Lignes de données formatées
line_shape = "KLPD Shape & " + " & ".join([format_val(v) for v in shape_values]) + ' \\\\'
line_energy = "KLPD Energy & " + " & ".join([format_val(v) for v in energy_values]) + ' \\\\'

# Fin de tableau
footer = ['\\end{tabular}']

# Combine tout
lines = header + [line_shape, line_energy] + footer

# Sauvegarde dans le fichier
with open(save_path, 'w') as f:
    for line in lines:
        f.write(line + "\n")

print(f"Tableau LaTeX sauvegardé dans : {save_path}")

