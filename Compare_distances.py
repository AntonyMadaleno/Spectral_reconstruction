from libHSI.HSI_distances import *
from distances import *

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

# Functions
def generate_gaussian(X, Center=600.0, FWHM=50, Amplitude=1.0):
    """Génère une gaussienne pour les paramètres donnés."""
    sigma = FWHM / (2 * np.sqrt(2 * np.log(2)))  # Conversion FWHM -> écart-type
    return Amplitude * np.exp(-0.5 * ((X - Center) / sigma) ** 2)

#################################################################################################################################################

def format_significant(value):
    """Formate un nombre pour qu'il ait 3 chiffres significatifs."""
    return value #float(f"{value:.2e}")

#################################################################################################################################################

def generate_latex_tables(results):
    """
    Génère des tableaux LaTeX pour chaque distance et chaque variation dans le dictionnaire `results`.

    :param results: Dictionnaire contenant les données des distances et des variations.
    :return: Chaîne de texte contenant les tableaux au format LaTeX.
    """
    latex_tables = ""

    for variation in results.keys():        # Parcours des variations (center, fwhm, amplitude, offset)
        for distance in results[variation]: # Parcours des distances pour chaque variation
            if distance == variation:       # Ignore la colonne des variations elle-même
                continue
            
            # Début du tableau LaTeX
            table = "\\begin{tabular}{|" + "l|" + "P|" * len(results[variation][variation]) + "}\n"
            table += "\\hline\n"
            
            # Ligne des en-têtes avec les valeurs de variation
            table += f"\t{variation.capitalize()} & " + " & ".join(map(str, results[variation][variation])) + " \\\\\t"
            table += "\\hline\n"
            
            # Ligne avec les valeurs de la distance
            table += f"\t{distance} & " + " & ".join(map(str, results[variation][distance])) + " \\\\\t"
            table += "\\hline\n"
            
            # Fin du tableau
            table += "\\end{tabular}\n\n"
            
            # Ajout du tableau au résultat global
            latex_tables += table

    return latex_tables

#################################################################################################################################################

# Prepare data for tests

# - generate X
X = np.arange(start=300, stop=901, step=1.0)

# 0 - generate Reference
Reference = generate_gaussian(X, Center=600, FWHM=60, Amplitude= 1.00) + 0.6

# 1 - generate gaussians with varying centers with amplitude = 1, fwhm = 50
Var_centers = []
for t in range(0, 41):
    center = 600 - 200 + (200 / 20) * t
    Var_centers.append( generate_gaussian(X, Center= center, FWHM=60, Amplitude= 1.00) + 0.6)

# 2 - generate gaussians with varying fwhm with amplitude = 1, center = 600
Var_fwhms = []
for t in range(0, 41):
    fwhm = 60 - 50 + (50 / 20) * t
    Var_fwhms.append(generate_gaussian(X, Center=600, FWHM=fwhm, Amplitude= 1.00) + 0.6)

# 3 - generate gaussians with varying amplitude with center = 600, fwhm = 50
Var_amps = []
for t in range(0, 41):
    Var_amps.append(Reference * (0.025 * t + 0.5))

# 4 - generate gaussians with varying offsets
Var_offs = []
for t in range(0, 41):
    offset = 0.6 - 0.5 + (0.5 / 20) * t
    Var_offs.append(generate_gaussian(X, Center=600, FWHM=60, Amplitude= 1.00) + offset)

# - generate dictionary to save the distances estimations
keys_variations = ['center', 'fwhm', 'amplitude', 'offset']
keys_distances = ['SAM', 'SGA', 'SCA', 'SID', 'Minkowski L1', 'Minkowski L2', 'Chebyshev', 'KLPD Energy', 'KLPD Shape', 'KLPD Sum']

# Initialisation du dictionnaire avec une clé supplémentaire pour les valeurs des variations
results = {key: {dist: [] for dist in keys_distances + [key]} for key in keys_variations}

# Running tests

# Calculate distances between Reference and generated gaussians
for variation, datasets in zip(keys_variations, [Var_centers, Var_fwhms, Var_amps, Var_offs]):
    for t, data in enumerate(datasets):
        # Calculer les distances définies dans HSI_distances.py et distances.py
        results[variation]['SAM'].append(format_significant(dist_SAM(Reference, data)))
        results[variation]['SGA'].append(format_significant(dist_SGA(Reference, data)))
        results[variation]['SCA'].append(format_significant(dist_SCA(Reference, data)))
        results[variation]['SID'].append(format_significant(dist_SID(Reference, data)))
        results[variation]['Minkowski L1'].append(format_significant(dist_Minkowski(Reference, data, k=1)))
        results[variation]['Minkowski L2'].append(format_significant(dist_Minkowski(Reference, data, k=2)))
        results[variation]['Chebyshev'].append(format_significant(dist_Chebyshev(Reference, data)))
        results[variation]['KLPD Shape'].append(format_significant(KLPD_Shape(Reference, data)))
        results[variation]['KLPD Energy'].append(format_significant(KLPD_Energy(Reference, data)))
        results[variation]['KLPD Sum'].append(format_significant(KLPD_SUM(Reference, data)))
        
        # Ajouter la valeur de variation correspondante
        if variation == 'center':
            results[variation][variation].append(- 200 + (200 / 20) * t)
        if variation == 'fwhm':
            results[variation][variation].append(- 50 + (50 / 20) * t)
        if variation == 'amplitude':
            results[variation][variation].append(0.025 * t + 0.5)
        if variation == 'offset':
            results[variation][variation].append(- 0.5 + (0.5 / 20) * t)

# Saving data as CSV using pandas dataframes
from tkinter import filedialog

folder_path = filedialog.askdirectory()

def generate_distinct_colors(n):
    return [mcolors.hsv_to_rgb((i / n, 1.0, 1.0)) for i in range(n)]

# Convert to hex
colors = [mcolors.to_hex(rgb) for rgb in generate_distinct_colors(len(keys_distances))]
colors_var = [mcolors.to_hex(rgb) for rgb in generate_distinct_colors(len(keys_variations))]

# Sauvegarder les résultats dans des CSV
for distance in keys_distances:
    for variation in keys_variations:
        df = pd.DataFrame({
            variation: results[variation][variation],
            distance: results[variation][distance]
        })
        os.makedirs(f"{folder_path}/{distance}", exist_ok=True)
        df.to_csv(f"{folder_path}/{distance}/distances_{variation}.csv", index=False)

# Génération des graphiques des courbes
for variation, datasets in zip(keys_variations, [Var_centers, Var_fwhms, Var_amps, Var_offs]):
    plt.figure(figsize=(12, 6))
    plt.fill_between(X, Reference, alpha=0.3, color='#748a0c', label="Référence")  # Courbe de référence
    for data in datasets:
        plt.plot(X, data, linewidth=2, alpha=0.5, label="Variation")  # Courbes des gaussiennes
    
    # Configuration des axes
    plt.xlabel(r"$\lambda\ (nm)$", fontsize=14)
    plt.ylabel(r"$E\ (w)$", fontsize=14)
    plt.tick_params(axis='both', which='major', labelsize=12)
    
    # Sauvegarde du graphique
    os.makedirs(f"{folder_path}/Curves_plots", exist_ok=True)
    plt.savefig(f"{folder_path}/Curves_plots/gaussians_{variation}.png", bbox_inches='tight', pad_inches=0)
    plt.close()

# Styles de ligne disponibles
linestyles = ['-', '--', '-.', ':', (0, (3, 5, 1, 5))]  # tu peux en ajouter d'autres si nécessaire

###########################################################################################################################################################

# Génération des graphiques avec des axes X indépendants pour chaque variation
for distance in keys_distances:
    fig, ax_base = plt.subplots(figsize=(12, 6))

    axes = [ax_base]
    
    # Première courbe : axe principal
    variation = keys_variations[0]
    color = colors_var[0 % len(colors_var)]
    linestyle = linestyles[0 % len(linestyles)]
    
    ax_base.plot(results[variation][variation], results[variation][distance],
                 linewidth=3, alpha=0.5, label=variation,
                 color=color, linestyle=linestyle)
    ax_base.set_xlabel(variation, fontsize=14, color=color)
    ax_base.tick_params(axis='x', labelcolor=color)
    ax_base.set_ylabel(distance, fontsize=14)
    
    # Courbes suivantes : axes X indépendants
    for idx, variation in enumerate(keys_variations[1:], start=1):
        ax_new = ax_base.twiny()
        ax_new.spines["top"].set_position(("axes", 1 + 0.1 * (idx - 1)))  # Décalage des axes
        ax_new.spines["top"].set_visible(True)
        color = colors_var[idx % len(colors_var)]
        linestyle = linestyles[idx % len(linestyles)]

        ax_new.plot(results[variation][variation], results[variation][distance],
                    linewidth=3, alpha=0.5, label=variation,
                    color=color, linestyle=linestyle)
        ax_new.set_xlabel(variation, fontsize=14, color=color)
        ax_new.tick_params(axis='x', labelcolor=color)
        axes.append(ax_new)

    # Légende globale
    lines_labels = [ax.get_legend_handles_labels() for ax in axes]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]

    # Sauvegarde
    os.makedirs(f"{folder_path}/Distance_plots/{distance}", exist_ok=True)
    plt.savefig(f"{folder_path}/Distance_plots/{distance}/distance_{distance}.png", bbox_inches='tight', pad_inches=0)
    plt.close()

###########################################################################################################################################################

# Génération des graphiques des distances en fonction de la variation
for variation in keys_variations:
    fig, ax_base = plt.subplots(figsize=(12, 6))

    axes = [ax_base]
    color_base = colors[0]
    linestyle_base = linestyles[0]
    
    # Première courbe sur l'axe principal
    distance = keys_distances[0]
    ax_base.plot(results[variation][variation], results[variation][distance],
                 linewidth=3, alpha=1.0, label=f"{distance}",
                 color=color_base, linestyle=linestyle_base)
    ax_base.set_ylabel(distance, fontsize=14, color=color_base)
    ax_base.tick_params(axis='y', labelcolor=color_base)
    
    # Courbes suivantes sur des axes secondaires
    for idx, distance in enumerate(keys_distances[1:], start=1):
        ax_new = ax_base.twinx()
        ax_new.spines["right"].set_position(("axes", 1 + 0.1 * (idx - 1)))
        ax_new.spines["right"].set_visible(True)
        color = colors[idx % len(colors)]
        linestyle = linestyles[idx % len(linestyles)]
        
        ax_new.plot(results[variation][variation], results[variation][distance],
                    linewidth=3, alpha=0.5, label=f"{distance}",
                    color=color, linestyle=linestyle)
        ax_new.set_ylabel(distance, fontsize=14, color=color)
        ax_new.tick_params(axis='y', labelcolor=color)
        axes.append(ax_new)

    # Axe X commun
    ax_base.set_xlabel(f"{variation}", fontsize=14)
    ax_base.tick_params(axis='x', labelsize=12)
    
    # Légende combinée
    lines_labels = [ax.get_legend_handles_labels() for ax in axes]
    lines, labels = [sum(lol, []) for lol in zip(*lines_labels)]

    # Sauvegarde
    os.makedirs(f"{folder_path}/Distance_plots/{variation}", exist_ok=True)
    plt.savefig(f"{folder_path}/Distance_plots/{variation}/distance_{variation}.png", bbox_inches='tight', pad_inches=0)
    plt.close()

print("All calculations, CSV exports, and plots completed.")

# Exemple d'utilisation avec le dictionnaire `results` existant
latex_output = generate_latex_tables(results)

os.makedirs(f"{folder_path}/LaTeX_Tables", exist_ok=True)

# Sauvegarde dans un fichier LaTeX
with open(f"{folder_path}/LaTeX_Tables/tables_output.tex", "w") as f:
    f.write(latex_output)

print("Les tableaux LaTeX ont été générés et sauvegardés dans 'tables_output.tex'.")
