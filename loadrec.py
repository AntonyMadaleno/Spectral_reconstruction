import pickle as pkl
import numpy as np

def load_coefficients(logs={}, index=0):
    """
    Charge les vecteurs de coefficients successifs pour un index donné.
    
    Parameters:
        logs (dict): Dictionnaire de données chargé depuis le fichier pickle.
        index (int): L'index à extraire.
    
    Returns:
        np.ndarray: Tableau 2D où chaque ligne correspond à un vecteur de coefficients.
    """
    if index not in logs:
        print(f"L'index {index} n'est pas présent dans le dictionnaire.")
        return np.array([])
    
    # On récupère la liste des vecteurs de coefficients associés à l'index
    coeff_list = logs[index].get('coefficients', [])
    
    # Conversion en tableau numpy
    return np.array(coeff_list)

def load_reconstructions(logs={}, data=[], index=0):
    """
    Charge et reconstruit le spectre final à partir des vecteurs de coefficients.
    
    Étapes:
        1. Charger les coefficients via load_coefficients.
        2. Utiliser le dernier vecteur de la liste (la dernière reconstruction enregistrée) afin de reconstruire le spectres
    
    Parameters:
        logs (dict): Dictionnaire de données chargé depuis le fichier pickle.
        index (int): L'index à extraire.
    
    Returns:
        np.ndarray: Vecteur 1D représentant le spectre reconstruit (intensité en fonction de la longueur d'onde).
    """
    # 1. Charger les coefficients
    coeff_array = load_coefficients(logs, index)
    if coeff_array.size == 0:
        print(f"Aucun coefficient trouvé pour l'index {index}.")
        return np.array([])
    
    # 2. Le dernier vecteur est la reconstruction finale
    final_coeff = np.array( coeff_array[-1] ) / 100.0

    # 3. reconstruction
    reconstruction = np.sum(data * final_coeff[:, np.newaxis], axis=0)
    
    # Si une transformation (par exemple via une base) était nécessaire, 
    # elle serait appliquée ici. Pour cet exemple, on suppose que le vecteur de coefficients
    # correspond directement au spectre reconstruit.
    return reconstruction

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from tkinter import filedialog
    
    ######################################################################################################################################

    def resample_spectra(spectra, definition=1.0, low_bound=360.0, high_bound=760.0):
        """
        Resamples the given spectrum based on the provided definition (interval size between points)
        and wavelength bounds using linear interpolation.

        Parameters:
        - spectra: numpy array with 2 columns (wavelength, intensity)
        - definition: step size or resolution for the new wavelength sampling (default 1.0 nm)
        - low_bound: lower bound of the wavelength range (default 360.0 nm)
        - high_bound: upper bound of the wavelength range (default 760.0 nm)

        Returns:
        - resampled_curve: numpy array with 2 columns (wavelength, resampled intensity)
        """
        # Extract wavelength and intensity from the input spectra
        wavelengths = spectra[:, 0]
        intensities = spectra[:, 1]
        
        # Generate new wavelength range based on the definition and bounds
        new_wavelengths = np.arange(low_bound, high_bound + definition, definition)
        
        # Use numpy's interp function to perform linear interpolation
        resampled_intensities = np.interp(new_wavelengths, wavelengths, intensities)
        
        return resampled_intensities, new_wavelengths

    ######################################################################################################################################

    # Définir la gamme de longueurs d'onde
    wavelength = np.arange(380, 761, 1.0)  # de 380 à 760 nm

    # Charger les spectres des LEDs
    data = []
    filepath_leds = filedialog.askopenfilenames(title="Sélectionnez les fichiers LED")
    for filename in filepath_leds:
        spectrum = resample_spectra(np.loadtxt(filename).astype(np.double), 
                                    definition=1.0, low_bound=380, high_bound=760)[0]
        data.append(spectrum)
    data = np.array(data)  # data.shape = (nombre_de_LEDs, nombre_de_longueurs)

    # Charger le dictionnaire de données depuis le fichier pickle.

    pickle_file = filedialog.askopenfilename(title='reconstructions manuelles')
    try:
        with open(pickle_file, 'rb') as f:
            logs = pkl.load(f)
    except FileNotFoundError:
        print(f"Fichier '{pickle_file}' non trouvé. Vérifiez le chemin d'accès.")
        logs = {}
    
    # Définir l'index à utiliser (exemple : 0)
    index_to_load = int(input("Entrez l'index du spectre que vous souhaiter afficher :\t"))
    
    # Charger le spectre reconstruit
    spectre = load_reconstructions(logs, data, index=index_to_load)
    
    if spectre.size > 0:
        plt.figure()
        plt.plot(wavelength, spectre, lw= 4)
        plt.title('Spectre reconstruit')
        plt.xlabel(r"Longueur d'onde $\lambda$ (nm)")
        plt.ylabel("Intensité")
        plt.show()
    else:
        print("Aucun spectre reconstruit à afficher.")
