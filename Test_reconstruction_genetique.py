from Optimiseur import *
from tkinter import filedialog
import matplotlib.colors as mcolors
import json
import os
from matplotlib import rc

CASE = 0 # 0 = Real target, 1 = Ideal case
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

# Extract LED file paths
filepath_leds = filedialog.askopenfilenames(title="Load LEDs")

for filename in filepath_leds:
    data.append( resample_spectra( np.loadtxt(filename).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760 )[0] )

data = np.array(data)

"""
for i in range(len(filepath_leds)):
    plt.figure(figsize=(12, 8))
    plt.plot(wavelength, data[i,:], lw=4, color= colors[i])

    # Customize plot
    plt.xlabel('Longueur d\'onde (nm)')
    plt.ylabel('Energie (W)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
"""

if CASE == 0:
    target_path = filedialog.askopenfilename()
    target = resample_spectra( np.loadtxt(target_path).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760)[0]

else:
    r_vec = np.random.random(len(data))
    r_vec = 1.00 * r_vec / np.max(r_vec)
    target = np.sum(data * r_vec[:, np.newaxis], axis=0)
    print(r_vec)


# Define genetic algorithm parameters
gp_size = 2000
gp_generations = 300

# Coefficients
coeffs = {}

# Scores over time
scores = {}
coeffs = {}
predicted = {}

coeffs['SAM'] = genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SAM, True, False)])
coeffs['Euclide'] = genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Euclidienne, True, False)])
coeffs['KLPD Shape'] = genetic_algorithm(data, target, gp_size, gp_generations, distances= [(KLPD_Shape, True, False)])
coeffs['KLPD Energy'] = genetic_algorithm(data, target, gp_size, gp_generations, distances= [(KLPD_Energy, True, False)])
coeffs['KLPD Sum'] = genetic_algorithm(data, target, gp_size, gp_generations, distances= [(KLPD_SUM, True, False)])
coeffs['SID'] = genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SID, True, False)])

print(coeffs)

# Evaluate coefficients using the genetic algorithm for different distance metrics
predicted['SAM']         = np.sum(data * coeffs['SAM'][:, np.newaxis], axis=0)
predicted['Euclide']     = np.sum(data * coeffs['Euclide'][:, np.newaxis], axis=0)
predicted['KLPD Shape']  = np.sum(data * coeffs['KLPD Shape'][:, np.newaxis], axis=0)
predicted['KLPD Energy'] = np.sum(data * coeffs['KLPD Energy'][:, np.newaxis], axis=0)
predicted['KLPD Sum']    = np.sum(data * coeffs['KLPD Sum'][:, np.newaxis], axis=0)
predicted['SID']         = np.sum(data * coeffs['SID'][:, np.newaxis], axis=0)


# Define plot properties
line_width = 3
opacity = 0.8

def generate_distinct_colors(n):
    return [mcolors.hsv_to_rgb((i / n, 1.0, 1.0)) for i in range(n)]

# Convert to hex
colors = [mcolors.to_hex(rgb) for rgb in generate_distinct_colors(len(predicted.keys()))]

# Liste de styles de pointillés disponibles
linestyles = ['--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 5)), (0,(1,3,1))]  # tu peux en rajouter si nécessaire

plt.figure(figsize=(12, 3))

# Affichage du spectre cible (Target)
plt.fill_between(wavelength, target, alpha=opacity / 4, color='black', label='Target')

# Affichage des spectres prédits avec des styles différents
for idx, (key, spectrum) in enumerate(predicted.items()):
    style = linestyles[idx % len(linestyles)]  # boucler si plus de spectres que de styles
    plt.plot(wavelength, spectrum, color=colors[idx], linestyle=style, lw=line_width, alpha=opacity, label=key)

# Personnalisation du graphique
plt.xlabel("Wavelength (nm)")
plt.ylabel("Le [W/(sr*sqm*nm)]")
plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Calcul des distances KLPD pour chaque méthode
klpd1 = {}
klpd2 = {}

for key in predicted.keys():
    # Supposons que KLPD renvoie un couple [shape, energy]
    klpd_val = KLPD(predicted[key], target)
    klpd1[key] = klpd_val[0]
    klpd2[key] = klpd_val[1]

    print(f"{key}\t Shape = {klpd_val[0]}\t Energy = {klpd_val[1]}")

# Récupération des méthodes dans l'ordre
methods = list(predicted.keys())
x = np.arange(len(methods))    # positions des groupes sur l'axe des x
width = 0.4                    # largeur des barres

# Création de la figure avec deux axes (twinx)
fig, ax1 = plt.subplots(figsize=(12, 8), constrained_layout=True)

# Barres pour la différence de Shape (axe de gauche)
shape_values = [klpd1[m] for m in methods]
bars1 = ax1.bar(x - width/2, shape_values, width, label="Shape Difference", color='skyblue')
ax1.set_ylabel("Shape Difference", fontsize=14)
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=12)
ax1.grid(True, axis='y', linestyle='--', alpha=0.3)

# Création de l'axe de droite pour la différence d'Energy
ax2 = ax1.twinx()
energy_values = [klpd2[m] for m in methods]
bars2 = ax2.bar(x + width/2, energy_values, width, label="Energy Difference", color='salmon')
ax2.set_ylabel("Energy Difference", fontsize=14)

# Combinaison des légendes des deux axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=12)
plt.show()
