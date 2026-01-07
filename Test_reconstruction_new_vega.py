#TEST NEW VEGA

from Optimiseur import *
from tkinter import filedialog
from libHSI.HSI_distances import *
from distances import *

# Exemple d'utilisation
if __name__ == '__main__':

    # Define parameters for wavelengths and data
    wavelength = np.arange(380, 761, 1.0)  # Wavelength range [380, 760] with step 10

    # Load LEDs
    data = []

    # Extract LED file paths
    filepath_leds = filedialog.askopenfilenames(title="Load LEDs")

    for filename in filepath_leds:
        data.append( resample_spectra( np.loadtxt(filename).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760 )[0] )

    data = np.array(data)

    target_path = filedialog.askopenfilename()
    target = resample_spectra( np.loadtxt(target_path).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760)[0]
    
    # Paramètres de l'algorithme
    params = {
        'generations': 500,
        'population_size': 1000,
        'elitism_rate': 0.02,
        'mutation_rate': 0.05,
        'crossover_rate': 1.0
    }
    
    def Energy(S1, S2):
        k1 = np.trapz(S1)
        k2 = np.trapz(S2)
        return np.abs(k1 - k2)
    
    distances = [KLPD_Energy, KLPD_Shape]
    
    # Coefficients de sélection pour combiner les distances (doivent sommer à 1)
    selection_coeffs = [0.1, 0.9]
    
    best_coeffs = optimize_coefficients(target, data, params, distances, selection_coeffs)

    result = np.sum(data * best_coeffs[:, np.newaxis], axis=0)
    
    # Plot résultats
    opacity = 0.5
    line_width = 4

    plt.figure(figsize=(12, 8))
    plt.plot(wavelength, target, alpha= opacity, lw=line_width, label='Target')
    plt.plot(wavelength, result, lw=line_width, alpha=opacity, label='Résultat')

    # Customize plot
    plt.xlabel('Longueur d\'onde (nm)')
    plt.ylabel('Energie (W)')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
