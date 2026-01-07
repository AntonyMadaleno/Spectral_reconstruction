import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
import numpy as np
import tifffile
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import os
import re

#==============================================================================================================================================================#
#==============================================================================================================================================================#
#==============================================================================================================================================================#

def load_envi_image(bin_file_path, hdr_file_path=None):
    """
    Load a hyperspectral image from ENVI format files (.bin/.hdr)
    
    Parameters:
    -----------
    bin_file_path : str
        Path to the binary file containing the raw hyperspectral data (.bin or .dat)
    hdr_file_path : str, optional
        Path to the header file (.hdr). If None, assumes same name as bin_file with .hdr extension
    
    Returns:
    --------
    hyperspectral_cube : np.ndarray
        3D numpy array with shape (height, width, bands)
    wavelengths : np.ndarray
        1D numpy array containing the wavelengths for each band
    """
    import os

    # If header file path is not provided, construct it from binary file path
    if hdr_file_path is None:
        hdr_file_path = os.path.splitext(bin_file_path)[0] + '.hdr'
    
    # Check if files exist
    if not os.path.exists(bin_file_path):
        raise FileNotFoundError(f"Binary file not found: {bin_file_path}")
    if not os.path.exists(hdr_file_path):
        raise FileNotFoundError(f"Header file not found: {hdr_file_path}")
    
    # Parse the header file to extract metadata
    header_info = {}
    wavelengths_list = []
    in_wavelength_block = False

    with open(hdr_file_path, 'r') as f:
        for raw_line in f:
            line = raw_line.strip()
            # Detect the start of the wavelength block
            if line.lower().startswith('wavelength') and '=' in line and line.endswith('{'):
                in_wavelength_block = True
                continue
            # If inside the wavelength block, collect values until '}' is found
            if in_wavelength_block:
                if line.endswith('}'):
                    in_wavelength_block = False
                    continue
                # Remove any trailing commas or braces
                value = line.rstrip(',').strip()
                if value:
                    wavelengths_list.append(float(value))
                continue
            # Outside wavelength block, parse key=value pairs
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip().lower()
                value = value.strip()
                # Only keep non-wavelength entries here
                if not key == 'wavelength':
                    header_info[key] = value
    
    # Extract essential parameters
    try:
        samples = int(header_info['samples'])  # Width
        lines = int(header_info['lines'])      # Height
        bands = int(header_info['bands'])      # Number of spectral bands
        
        # Data type mapping
        data_type_map = {
            '1': np.uint8,
            '2': np.int16,
            '3': np.int32,
            '4': np.float32,
            '5': np.float64,
            '12': np.uint16,
            '13': np.uint32
        }
        data_type = data_type_map.get(header_info.get('data type', '4'), np.float32)
        
        # Interleave format (default is BSQ - Band Sequential)
        interleave = header_info.get('interleave', 'bsq').lower()
        
    except KeyError as e:
        raise ValueError(f"Missing required header parameter: {e}")
    
    # Convert wavelengths list to numpy array
    if wavelengths_list:
        wavelengths = np.array(wavelengths_list, dtype=np.float32)
    else:
        print("Warning: No wavelength information found in header. Creating default range.")
        wavelengths = np.arange(bands, dtype=np.float32)
    
    # Load binary data
    data = np.fromfile(bin_file_path, dtype=data_type)
    
    # Reshape data according to interleave format
    if interleave == 'bsq':  # Band Sequential
        hyperspectral_cube = data.reshape((bands, lines, samples))
        hyperspectral_cube = np.transpose(hyperspectral_cube, (1, 2, 0))  # (lines, samples, bands)
    elif interleave == 'bil':  # Band Interleaved by Line
        hyperspectral_cube = data.reshape((lines, bands, samples))
        hyperspectral_cube = np.transpose(hyperspectral_cube, (0, 2, 1))  # (lines, samples, bands)
    elif interleave == 'bip':  # Band Interleaved by Pixel
        hyperspectral_cube = data.reshape((lines, samples, bands))
    else:
        raise ValueError(f"Unsupported interleave format: {interleave}")
    
    return hyperspectral_cube, wavelengths

#==============================================================================================================================================================#
#==============================================================================================================================================================#
#==============================================================================================================================================================#

def load_spectrum_file(file_path):
    """
    Load spectral data from a .spd or .csv file.
    
    The function supports:
    - Files with or without header lines (column names)
    - Flexible separators (comma, semicolon, tab, space)
    - Skips comment lines starting with '#'
    
    Parameters:
    -----------
    file_path : str
        Path to the spectrum file (.spd or .csv)
        File format: first column = wavelengths, second column = values
    
    Returns:
    --------
    spectrum_values : np.ndarray
        1D numpy array containing the spectral values
    wavelengths : np.ndarray
        1D numpy array containing the corresponding wavelengths
    """
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Spectrum file not found: {file_path}")
    
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    if ext not in ['.csv', '.spd']:
        raise ValueError(f"Unsupported file format: {ext}")
    
    # Try different separators and auto-detect header
    separators = [',', ';', '\t', ' ']
    data = None
    
    for sep in separators:
        try:
            # Try reading without header first
            df = pd.read_csv(file_path, sep=sep, comment='#', header=None)
            
            # Try converting first row to float to check if it's a header
            try:
                float(df.iloc[0, 0])
                has_header = False
            except:
                has_header = True
            
            # Reload with header if needed
            if has_header:
                df = pd.read_csv(file_path, sep=sep, comment='#', header=0)
            
            if df.shape[1] >= 2:
                data = df
                break
        except Exception:
            continue

    if data is None or data.shape[1] < 2:
        raise ValueError("Could not parse file or file has less than 2 columns")

    try:
        wavelengths = data.iloc[:, 0].astype(np.float32).values
        spectrum_values = data.iloc[:, 1].astype(np.float32).values
    except Exception as e:
        raise ValueError(f"Could not convert spectral values to float: {e}")
    
    # Remove NaNs
    valid = ~(np.isnan(wavelengths) | np.isnan(spectrum_values))
    wavelengths = wavelengths[valid]
    spectrum_values = spectrum_values[valid]
    
    # Sort by wavelength
    sort_idx = np.argsort(wavelengths)
    wavelengths = wavelengths[sort_idx]
    spectrum_values = spectrum_values[sort_idx]
    
    return spectrum_values, wavelengths

#==============================================================================================================================================================#
#==============================================================================================================================================================#
#==============================================================================================================================================================#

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

#==============================================================================================================================================================#
#==============================================================================================================================================================#
#==============================================================================================================================================================#

def resample_spectra_to_common_wavelengths(spectra_list, wavelength_list, 
                                         interpolation_method='linear'):
    """
    Resample multiple spectra to their common wavelength range
    
    Parameters:
    -----------
    spectra_list : list of np.ndarray
        List of spectral value arrays
    wavelength_list : list of np.ndarray
        List of corresponding wavelength arrays
    interpolation_method : str, optional
        Interpolation method ('linear', 'cubic', 'nearest'). Default is 'linear'
    
    Returns:
    --------
    resampled_spectra : list of np.ndarray
        List of resampled spectral values at common wavelengths
    common_wavelengths : np.ndarray
        Common wavelength grid used for resampling
    """
    
    # Input validation
    if len(spectra_list) != len(wavelength_list):
        raise ValueError("Number of spectra and wavelength arrays must match")
    
    if len(spectra_list) == 0:
        raise ValueError("Input lists cannot be empty")
    
    # Find the common wavelength range (intersection of all ranges)
    wavelength_mins = []
    wavelength_maxs = []
    
    for wavelengths in wavelength_list:
        wavelength_mins.append(np.min(wavelengths))
        wavelength_maxs.append(np.max(wavelengths))
    
    # Common range is the intersection
    common_min = np.max(wavelength_mins)
    common_max = np.min(wavelength_maxs)
    
    if common_min >= common_max:
        raise ValueError("No common wavelength range found among all spectra")
    
    print(f"Common wavelength range: [{common_min:.2f}, {common_max:.2f}]")
    
    # Determine common wavelength grid resolution
    # Use the finest resolution among all input spectra within the common range
    min_resolution = float('inf')
    
    for wavelengths in wavelength_list:
        # Filter to common range
        in_range = (wavelengths >= common_min) & (wavelengths <= common_max)
        range_wavelengths = wavelengths[in_range]
        
        if len(range_wavelengths) > 1:
            resolution = np.median(np.diff(np.sort(range_wavelengths)))
            min_resolution = min(min_resolution, resolution)
    
    # Create common wavelength grid
    num_points = int((common_max - common_min) / min_resolution) + 1
    common_wavelengths = np.linspace(common_min, common_max, num_points)
    
    print(f"Common wavelength grid: {len(common_wavelengths)} points, "
          f"resolution: {min_resolution:.3f}")
    
    # Resample all spectra to common grid
    resampled_spectra = []
    
    for i, (spectrum, wavelengths) in enumerate(zip(spectra_list, wavelength_list)):
        try:
            resampled = resample_spectrum_to_wavelengths(
                spectrum, wavelengths, common_wavelengths, interpolation_method
            )
            resampled_spectra.append(resampled)
            
        except Exception as e:
            raise ValueError(f"Failed to resample spectrum {i}: {str(e)}")
    
    return resampled_spectra, common_wavelengths

#==============================================================================================================================================================#
#==============================================================================================================================================================#
#==============================================================================================================================================================#

# Example usage and testing functions
def help_hsi_loader():
    """
    Test function to demonstrate usage of the hyperspectral processing functions
    """
    print("Hyperspectral Image and Spectral Data Processing Functions")
    print("=" * 60)
    print("\nExample usage:")
    
    print("\n1. Loading ENVI hyperspectral image:")
    print("   cube, wavelengths = load_envi_image('image.dat', 'image.hdr')")
    print("   # Returns: 3D cube (height, width, bands) and wavelength vector")
    
    print("\n2. Loading spectrum file:")
    print("   values, wavelengths = load_spectrum_file('spectrum.csv')")
    print("   # Returns: spectrum values and corresponding wavelengths")
    
    print("\n3. Resampling to specific wavelengths:")
    print("   target_wl = np.linspace(400, 800, 100)")
    print("   resampled = resample_spectrum_to_wavelengths(values, wavelengths, target_wl)")
    
    print("\n4. Resampling multiple spectra to common grid:")
    print("   resampled_list, common_wl = resample_spectra_to_common_wavelengths(")
    print("       [spectrum1, spectrum2], [wavelengths1, wavelengths2])")

class SpectralViewer:
    def __init__(self, master):
        self.master = master
        self.master.title("Spectral Image Viewer")
        self.data = None          # cube spectral (bands, H, W)
        self.wavelengths = None   # longueurs d'onde associées
        self.bands = 0
        self.height = self.width = 0
        self._build_ui()

    def _build_ui(self):
        # Barre de chargement
        top = tk.Frame(self.master)
        top.pack(padx=5, pady=5)
        tk.Button(top, text="Charger ENVI", command=self.load_envi).grid(row=0, column=0, padx=5)
        tk.Button(top, text="Charger TIFF", command=self.load_tiff).grid(row=0, column=1, padx=5)
        self.lbl_status = tk.Label(top, text="Aucun fichier chargé", fg="gray")
        self.lbl_status.grid(row=0, column=2, padx=10)

        # Boutons de visualisation
        vis_frame = tk.LabelFrame(self.master, text="Visualisation")
        vis_frame.pack(fill="x", padx=5, pady=5)
        self.btn_band  = tk.Button(vis_frame, text="Bande", state="disabled", command=self.display_band)
        self.btn_gray  = tk.Button(vis_frame, text="Niveaux de gris", state="disabled", command=self.display_gray)
        self.btn_false = tk.Button(vis_frame, text="Fausse couleur", state="disabled", command=self.false_color)
        self.btn_rgb   = tk.Button(vis_frame, text="RGB (XYZ→sRGB)", state="disabled", command=self.rgb_conversion)
        for i, btn in enumerate([self.btn_band, self.btn_gray, self.btn_false, self.btn_rgb]):
            btn.grid(row=0, column=i, padx=5, pady=5)

        # Zone de dessin
        fig_frame = tk.Frame(self.master)
        fig_frame.pack(fill="both", expand=True)
        self.fig, self.ax = plt.subplots()
        self.canvas = FigureCanvasTkAgg(self.fig, master=fig_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_click)

    def _enable_buttons(self):
        for btn in [self.btn_band, self.btn_gray, self.btn_false, self.btn_rgb]:
            btn.config(state="normal")

    def load_envi(self):
        hdr = filedialog.askopenfilename(filetypes=[("ENVI header", "*.hdr")])
        if not hdr:
            return
        bin_file = filedialog.askopenfilename(title="Fichier binaire (.bin/.dat)", filetypes=[("Binary", "*.bin *.dat")])
        if not bin_file:
            messagebox.showerror("Erreur", "Fichier binaire non sélectionné.")
            return
        try:
            # Charge le cube (width, height, bands) et les longueurs d'onde
            data_whb, wavelengths = load_envi_image(bin_file, hdr)
            # Réorganise en (bands, height, width)
            data = np.moveaxis(data_whb, 2, 0)           # (bands, height, width)
            self.data = data.astype(np.float32)
            self.wavelengths = wavelengths
            self.bands, self.height, self.width = self.data.shape
            self.lbl_status.config(text=f"ENVI chargé : {self.bands} bandes", fg="black")
            self.ax.clear(); self.canvas.draw()
            self._enable_buttons()
        except Exception as e:
            messagebox.showerror("Erreur ENVI", str(e))

    def load_tiff(self):
        path = filedialog.askopenfilename(filetypes=[("TIFF", "*.tif *.tiff")])
        if not path:
            return
        try:
            img = tifffile.imread(path)
            # Si c'est un TIFF RGB standard, on ignore
            if img.ndim == 3 and img.shape[2] == 3:
                self.lbl_status.config(text="TIFF RGB ignorée", fg="orange")
                return
            # Obtient toujours (bands, H, W)
            if img.ndim == 3 and img.shape[0] not in (3,):
                data = img
            else:
                data = np.moveaxis(img, -1, 0)
            self.data = data.astype(np.float32)
            self.wavelengths = None
            self.bands, self.height, self.width = self.data.shape
            self.lbl_status.config(text=f"TIFF chargé : {self.bands} bandes", fg="black")
            self.ax.clear(); self.canvas.draw()
            self._enable_buttons()
        except Exception as e:
            messagebox.showerror("Erreur TIFF", str(e))

    def display_band(self):
        idx = simpledialog.askinteger("Bande", f"Numéro de bande (1-{self.bands}) :")
        cmap = simpledialog.askstring("Colormap", "Nom de colormap:", initialvalue="viridis") or 'viridis'
        if not idx or idx<1 or idx>self.bands:
            return
        self.ax.clear()
        self.ax.imshow(self.data[idx-1], cmap=cmap)
        title = f"Bande {idx}"
        if self.wavelengths is not None:
            title += f" à {self.wavelengths[idx-1]:.1f} nm"
        self.ax.set_title(title)
        self.canvas.draw()

    def display_gray(self):
        gray = np.mean(self.data, axis=0)
        self.ax.clear()
        self.ax.imshow(gray, cmap='gray')
        self.ax.set_title('Niveaux de gris')
        self.canvas.draw()

    def false_color(self):
        r = simpledialog.askinteger('R', f'Bande R (1-{self.bands}):')
        g = simpledialog.askinteger('G', f'Bande G (1-{self.bands}):')
        b = simpledialog.askinteger('B', f'Bande B (1-{self.bands}):')
        if None in (r,g,b): return
        rgb = np.stack([self.data[r-1], self.data[g-1], self.data[b-1]], axis=-1)
        rgb = (rgb - rgb.min())/(rgb.max()-rgb.min())
        self.ax.clear()
        self.ax.imshow(rgb)
        labels = []
        for ch, idx in zip(['R','G','B'], [r,g,b]):
            if self.wavelengths is not None:
                labels.append(f"{ch}:{self.wavelengths[idx-1]:.1f}nm")
            else:
                labels.append(f"{ch}:{idx}")
        self.ax.set_title('Fausse couleur (' + ','.join(labels) + ')')
        self.canvas.draw()

    def rgb_conversion(self):
        if self.wavelengths is None:
            messagebox.showwarning("RGB", "Pas de données spectrales pour conversion RGB.")
            return
        img = np.zeros((self.height, self.width, 3), dtype=np.float32)
        # Pré-calcule CMF
        cmf_x = np.exp(-0.5*((self.wavelengths-600)/50)**2)
        cmf_y = np.exp(-0.5*((self.wavelengths-550)/50)**2)
        cmf_z = np.exp(-0.5*((self.wavelengths-450)/50)**2)
        M = np.array([[3.2406, -1.5372, -0.4986],[-0.9689,1.8758,0.0415],[0.0557,-0.2040,1.0570]])
        for y in range(self.height):
            for x in range(self.width):
                spec = self.data[:,y,x]
                X = np.sum(spec*cmf_x)
                Y = np.sum(spec*cmf_y)
                Z = np.sum(spec*cmf_z)
                rgb = M.dot([X,Y,Z])
                rgb = np.where(rgb<=0.0031308,12.92*rgb,1.055*np.power(rgb,1/2.4)-0.055)
                img[y,x,:] = rgb
        self.ax.clear()
        for i in range(0,3):
            img[:,:,i] = img[:,:,i] / np.max(img[:,:,i])
        self.ax.imshow(img)
        self.ax.set_title('RGB (XYZ→sRGB)')
        self.canvas.draw()

    def on_click(self, event):
        if self.data is None or event.xdata is None or event.ydata is None:
            return
        x, y = int(event.xdata), int(event.ydata)
        if 0<=x<self.width and 0<=y<self.height:
            spec = self.data[:,y,x]
            plt.figure()
            if self.wavelengths is not None:
                plt.plot(self.wavelengths, spec)
                plt.xlabel('Longueur d\'onde (nm)')
            else:
                plt.plot(np.arange(1, self.bands+1), spec)
                plt.xlabel('Bande')
            plt.ylabel('Intensité')
            plt.title(f'Spectrum ({x},{y})')
            plt.grid()
            plt.show()

if __name__ == '__main__':
    root = tk.Tk()
    SpectralViewer(root)
    root.mainloop()
