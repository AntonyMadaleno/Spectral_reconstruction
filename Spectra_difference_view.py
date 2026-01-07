import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import rc

rc('font', size=15)          # Default text size
rc('axes', titlesize=20)     # Title font size
rc('axes', labelsize=15)     # Axis label font size
rc('xtick', labelsize=12)    # X-tick label font size
rc('ytick', labelsize=12)    # Y-tick label font size
rc('legend', fontsize=12)    # Legend font size

def generate_sensor_sensitivities():
    # Génération d'un vecteur de longueurs d'onde allant de 400 à 700 nm
    wavelengths = np.linspace(400, 600, 301)  # 301 points (pas de 1 nm)
    
    # Paramètres pour les fonctions gaussiennes
    sigma = 30.0  # Ecart-type en nm
    
    # Courbe cible
    T  = np.exp(-((wavelengths - 475) / sigma  ) ** 2)
    E = np.trapezoid(T)

    # Courbe centrée à 550 nm
    S1 = np.exp(-((wavelengths - 550) / sigma  ) ** 2)
    S1 = S1 * 1.25*E / np.trapezoid(S1)
 
    return wavelengths, T, S1,

def generate_distinct_colors(n):
    return [mcolors.hsv_to_rgb((i / n, 1.0, 1.0)) for i in range(n)]

# Convert to hex
colors = [mcolors.to_hex(rgb) for rgb in generate_distinct_colors(4)]

def save_csv(filename, wavelengths, R, G, B):
    # Empilement des données en colonnes
    data = np.column_stack((wavelengths, R, G, B))
    header = "Wavelength (nm),R,G,B"
    # Sauvegarde avec 2 décimales
    np.savetxt(filename, data, delimiter=",", header=header, comments='', fmt="%.2f")
    print(f"Fichier CSV sauvegardé sous {filename}")

if __name__ == '__main__':
    # Génération des courbes de sensibilité
    from distances import *
    from libHSI.HSI_distances import *

    wavelengths, T, S1 = generate_sensor_sensitivities()
    
    # Sauvegarde dans un fichier CSV
    #save_csv("synthetic_sensor_sensitivities.csv", wavelengths, R, G, B)
    
    # Affichage des courbes pour vérification
    plt.figure(figsize=(7, 3))
    plt.plot(wavelengths, T,  label='Target',   color='black', lw= 3)
    plt.plot(wavelengths, S1, label=r'$S_4$', color= colors[3], lw= 3, alpha = 0.5)
    plt.fill_between(wavelengths, np.minimum(T,S1), label=r'Chevauchement', color= '#ffbb00', alpha = 0.3)
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Intensity')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()