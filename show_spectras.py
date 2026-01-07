from ngsa2 import *
from loadrec import *
import pickle as pkl
import numpy as np
import matplotlib.colors as mcolors
from matplotlib import rc
import os
import matplotlib.pyplot as plt
from tkinter import filedialog, Tk
from Optimiseur import *
import pandas as pd
from scipy.interpolate import interp1d
import csv

# Paramètres de style
rc('font', size=15)
rc('axes', titlesize=20)
rc('axes', labelsize=15)
rc('xtick', labelsize=12)
rc('ytick', labelsize=12)
rc('legend', fontsize=12)

def resample_spectrum_to_wavelengths(spectrum_values, original_wavelengths, target_wavelengths, 
                                   interpolation_method='linear'):
    """
    Resample spectral data to new wavelength grid using interpolation
    
    Parameters:
    -----------
    spectrum_values : np.ndarray
        Original spectral values
    original_wavelengths : np.ndarray
        Original wavelengths corresponding to spectrum_values
    target_wavelengths : np.ndarray
        Target wavelengths for resampling
    interpolation_method : str, optional
        Interpolation method ('linear', 'cubic', 'nearest'). Default is 'linear'
    
    Returns:
    --------
    resampled_spectrum : np.ndarray
        Resampled spectral values at target wavelengths
    """
    
    # Input validation
    if len(spectrum_values) != len(original_wavelengths):
        raise ValueError("Length of spectrum_values and original_wavelengths must match")
    
    # Sort original data by wavelength (required for interpolation)
    sort_indices = np.argsort(original_wavelengths)
    sorted_wavelengths = original_wavelengths[sort_indices]
    sorted_values = spectrum_values[sort_indices]
    
    # Check for wavelength range compatibility
    target_min, target_max = np.min(target_wavelengths), np.max(target_wavelengths)
    original_min, original_max = np.min(sorted_wavelengths), np.max(sorted_wavelengths)
    
    if target_min < original_min or target_max > original_max:
        print(f"Warning: Target wavelength range [{target_min:.2f}, {target_max:.2f}] "
              f"extends beyond original range [{original_min:.2f}, {original_max:.2f}]. "
              f"Extrapolation will be used.")
    
    # Create interpolation function
    try:
        if interpolation_method == 'linear':
            interp_func = interp1d(sorted_wavelengths, sorted_values, kind='linear', 
                                 bounds_error=False, fill_value='extrapolate')
        elif interpolation_method == 'cubic':
            interp_func = interp1d(sorted_wavelengths, sorted_values, kind='cubic', 
                                 bounds_error=False, fill_value='extrapolate')
        elif interpolation_method == 'nearest':
            interp_func = interp1d(sorted_wavelengths, sorted_values, kind='nearest', 
                                 bounds_error=False, fill_value='extrapolate')
        else:
            raise ValueError(f"Unsupported interpolation method: {interpolation_method}")
        
        # Perform interpolation
        resampled_spectrum = interp_func(target_wavelengths)
        
    except Exception as e:
        raise ValueError(f"Interpolation failed: {str(e)}")
    
    return resampled_spectrum

def get_cie_color_matching_functions(path=None):
    """
    Renvoie les vraies fonctions de correspondance CIE 1931 XYZ (observateur 2°)
    380-780 nm (pas 1 nm) :
    - si path=None → valeurs brutes codées.
    - si path donné → lecture CSV + interpolation.
    """
    wavelengths = np.arange(380, 781, 1, dtype=np.float32)

    if path is not None:
        wl_list, x_list, y_list, z_list = [], [], [], []
        with open(path, newline='') as f:
            reader = csv.reader(f)
            for row in reader:
                try:
                    wl, X, Y, Z = map(float, row[:4])
                except:
                    continue
                if 380 <= wl <= 780:
                    wl_list.append(wl)
                    x_list.append(X)
                    y_list.append(Y)
                    z_list.append(Z)
        src_wl = np.array(wl_list, dtype=np.float32)
        return (
            wavelengths,
            resample_spectrum_to_wavelengths(np.array(x_list), src_wl, wavelengths),
            resample_spectrum_to_wavelengths(np.array(y_list), src_wl, wavelengths),
            resample_spectrum_to_wavelengths(np.array(z_list), src_wl, wavelengths),
        )

    # Valeurs brutes (tronquées ici), issues de la table officielle CIE 1931 (2°)
    x_vals = """
    0.001368,0.002236,0.004243,0.007650,0.014310,0.023190,0.043510,0.077630,0.134380,
    0.214770,0.283900,0.328500,0.348280,0.348060,0.336200,0.318700,0.290800,0.251100,
    0.195360,0.142100,0.095640,0.057950,0.032010,0.014700,0.004900,0.002400,0.009300,
    0.029100,0.063270,0.109600,0.165500,0.225750,0.290400,0.359700,0.433450,0.512050,
    0.594500,0.678400,0.762100,0.842500,0.916300,0.978600,1.026300,1.056700,1.062200,
    1.045600,1.002600,0.938400,0.854450,0.751400,0.642400,0.541900,0.447900,0.360800,
    0.283500,0.218700,0.164900,0.121200,0.087400,0.063600,0.046770,0.032900,0.022700,
    0.015840,0.011359,0.008111,0.005790,0.004109,0.002899,0.002049,0.001440,0.001000,
    0.000690,0.000476,0.000332,0.000235,0.000166,0.000117,0.000083,0.000059,0.000042,
    0.000030,0.000021,0.000015,0.000011,0.000008,0.000006,0.000004
    """
    y_vals = """
    0.000039,0.000064,0.000120,0.000217,0.000396,0.000640,0.001210,0.002180,0.004000,
    0.007300,0.011600,0.016840,0.023000,0.029800,0.038000,0.048000,0.060000,0.073900,
    0.090980,0.112600,0.139020,0.169300,0.208020,0.258600,0.323000,0.407300,0.503000,
    0.608200,0.710000,0.793200,0.862000,0.914850,0.954000,0.980300,0.994950,1.000000,
    0.995000,0.978600,0.952000,0.915400,0.870000,0.816300,0.757000,0.694900,0.631000,
    0.566800,0.503000,0.441200,0.381000,0.321000,0.265000,0.217000,0.175000,0.138200,
    0.107000,0.081600,0.061000,0.044580,0.032000,0.023200,0.017000,0.011920,0.008210,
    0.005723,0.004102,0.002929,0.002091,0.001484,0.001047,0.000740,0.000520,0.000361,
    0.000249,0.000172,0.000120,0.000085,0.000060,0.000042,0.000030,0.000021,0.000015,
    0.000011,0.000008,0.000006,0.000004,0.000003,0.000002,0.000001,0.000001,0.000000
    """
    z_vals = """
    0.006450,0.010550,0.020050,0.036210,0.067850,0.110200,0.207400,0.371300,0.645600,
    1.039050,1.385600,1.622960,1.747060,1.782600,1.772110,1.744100,1.669200,1.528100,
    1.287640,1.041900,0.812950,0.616200,0.465180,0.353300,0.272000,0.212300,0.158200,
    0.111700,0.078250,0.057250,0.042160,0.029840,0.020300,0.013400,0.008750,0.005750,
    0.003900,0.002750,0.002100,0.001800,0.001650,0.001400,0.001100,0.001000,0.000800,
    0.000600,0.000340,0.000240,0.000190,0.000100,0.000049,0.000030,0.000020,0.000010,
    0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,
    0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,
    0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,
    0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000,0.000000
    """

    x_bar = np.fromstring(x_vals, sep=",", dtype=np.float32)
    y_bar = np.fromstring(y_vals, sep=",", dtype=np.float32)
    z_bar = np.fromstring(z_vals, sep=",", dtype=np.float32)

    x_bar = resample_spectrum_to_wavelengths(x_bar, np.linspace(380,780, np.size(x_bar)), wavelengths)
    y_bar = resample_spectrum_to_wavelengths(y_bar, np.linspace(380,780, np.size(y_bar)), wavelengths)
    z_bar = resample_spectrum_to_wavelengths(z_bar, np.linspace(380,780, np.size(z_bar)), wavelengths)

    assert len(x_bar) == len(wavelengths) == len(y_bar) == len(z_bar), (
        f"Attendu {len(wavelengths)} échantillons, "
        f"obtenus {len(x_bar)}, {len(y_bar)}, {len(z_bar)}"
    )

    return wavelengths, x_bar, y_bar, z_bar

def compute_chromaticity_coordinates(
    spectrum: np.ndarray,
    spectrum_wavelengths: np.ndarray,
    cmf_path: str = None
) -> tuple:
    """
    Calcule les coordonnées chromatiques (x, y) d'un spectre donné,
    selon l'observateur standard CIE 1931 (2°).

    Paramètres :
    ------------
    spectrum : np.ndarray (B,)
        Spectre spectral (puissance ou réflectance) à chaque longueur d'onde.
    spectrum_wavelengths : np.ndarray (B,)
        Longueurs d'onde correspondantes (en nm).
    cmf_path : str ou None
        Chemin vers un CSV CIE 1931 XYZ (colonnes λ, X, Y, Z). Si None, utilise
        la table codée en dur de get_cie_color_matching_functions().

    Retour :
    --------
    x, y : float
        Coordonnées chromatiques x et y.
    X, Y, Z : float
        Valeurs tristimulus CIE XYZ non normalisées.
    """
    # Charger les fonctions de correspondance colorimétriques
    cmf_wl, x_bar, y_bar, z_bar = get_cie_color_matching_functions(path=cmf_path)

    # Rééchantillonner les CMFs sur les longueurs d'onde du spectre
    x_r = resample_spectrum_to_wavelengths(x_bar, cmf_wl, spectrum_wavelengths)
    y_r = resample_spectrum_to_wavelengths(y_bar, cmf_wl, spectrum_wavelengths)
    z_r = resample_spectrum_to_wavelengths(z_bar, cmf_wl, spectrum_wavelengths)

    # Calcul du pas spectral moyen Δλ
    if spectrum_wavelengths.size > 1:
        d_lambda = np.mean(np.diff(spectrum_wavelengths))
    else:
        d_lambda = 1.0

    # Intégration (somme discrète) pour obtenir X, Y, Z
    X = np.sum(spectrum * x_r) * d_lambda
    Y = np.sum(spectrum * y_r) * d_lambda
    Z = np.sum(spectrum * z_r) * d_lambda

    # Coordonnées chromatiques
    denom = X + Y + Z
    if denom == 0:
        raise ValueError("Somme X+Y+Z nulle, impossible de calculer les chromaticités.")
    x = X / denom
    y = Y / denom

    return x, y, X, Y, Z

def spectrum_to_srgb_manual(X,Y,Z):
    
    XYZ = np.array([X, Y, Z])
    
    # Matrice de transformation XYZ -> lin RGB (sRGB)
    M = np.array([
        [ 3.2406, -1.5372, -0.4986],
        [-0.9689,  1.8758,  0.0415],
        [ 0.0557, -0.2040,  1.0570]
    ])
    
    RGB = M @ XYZ
    RGB = (RGB - np.min(RGB)) / (np.max(RGB) - np.min(RGB))
    
    return RGB

if __name__ == '__main__':
    root = Tk()
    root.withdraw()

    wavelength = np.arange(380, 761, 1.0)

    # Charger les courbes colorimétriques
    cmf_wl, x_bar, y_bar, z_bar = get_cie_color_matching_functions()


    # Charger spectres LEDs
    data = []
    labels = []
    colors = ["#300075", "#4000aa", "#4000ff", "#0000ff", "#0020cc", "#0066aa", "#00aa66", "#00dd33", "#dd7000", "#ff0000", "#dd0000", "#990000", "#400000", "#ffbb66"]
    #colors = ["#0000ff", "#0040cc", "#00ff00", "#ffff00", "#ff2000", "#f00000", "#800000", "#300000", "#ffbb66", "#ff9060"]
    files_leds = filedialog.askopenfilenames(title="Sélectionnez les fichiers LED")

    for fn in files_leds:
        spec = resample_spectra(np.loadtxt(fn).astype(np.double), definition=1.0,
                                low_bound=380, high_bound=760)[0]
        data.append(spec)

        x,y,X,Y,Z = compute_chromaticity_coordinates(spec, wavelength)
        rgb = spectrum_to_srgb_manual(X,Y,Z)
        #colors.append(rgb)

        label = os.path.splitext(os.path.basename(fn))[0]
        labels.append(label)

    data = np.array(data)

    plt.figure(figsize=(12, 4))

    for idx, spectra in enumerate(data):
        plt.plot(wavelength, spectra, color=colors[idx], alpha=0.8, lw=3, label=labels[idx])

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Le [W/(sr*sqm*nm)]")
    plt.legend()
    plt.tight_layout()
    plt.show()
