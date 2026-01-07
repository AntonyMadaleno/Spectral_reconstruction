import numpy as np
from loader import *
from tkinter import filedialog
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import convolve

from libHSI.HSI_distances import dist_KLPD

### TEST ###

# Fonction pour générer une gaussienne
def generate_gaussian(waves, center, fwhm, amplitude):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return amplitude * np.exp(-0.5 * ((waves - center) / sigma) ** 2)

rgb, I = open_tiff_file( filedialog.askopenfilename(title="open tiff file") )

lambda_min = 400
lambda_max = 780
lambda_step = 10
I, wavelengths = resample_HSI(I, np.arange(start = 400, stop = 781, step = 5), 
                                                  definition=lambda_step, low_bound=lambda_min, high_bound=lambda_max)

width, height, channels = I.shape

#Specral comparison
ref_1 = generate_gaussian(wavelengths, 475, 75, 0.5) + 0.1
ref_2 = generate_gaussian(wavelengths, 550, 100, 0.5) + 0.1
ref_3 = generate_gaussian(wavelengths, 625, 100, 0.5) + 0.1
ref_4 = generate_gaussian(wavelengths, 700, 75, 0.5) + 0.1

import matplotlib.pyplot as plt
from matplotlib import rc
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

# Config police
rc('font', size=15)
rc('axes', titlesize=20)
rc('axes', labelsize=15)
rc('xtick', labelsize=12)
rc('ytick', labelsize=12)
rc('legend', fontsize=12)

# Données
references = [ref_1, ref_2, ref_3, ref_4]
images = []

for ref in references:
    G, W = dist_KLPD(ref, I.reshape((width * height, channels)))
    img = (G + W).reshape((width, height))
    images.append(img)

# Valeurs communes pour l’échelle de couleur
vmin = min(img.min() for img in images)
vmax = max(img.max() for img in images)

# Création figure et axes
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
axs = axs.flatten()

# Affichage des images
for idx, img in enumerate(images):
    im = axs[idx].imshow(img, cmap='inferno', origin='upper', vmin=vmin, vmax=vmax)
    axs[idx].set_title(f"Ref {idx+1}")
    axs[idx].axis('off')

# Création d’un nouvel axe pour la colorbar, à droite de la grille complète
from matplotlib import gridspec

# Ajout d’un axe vertical à droite pour la colorbar pleine hauteur
fig.subplots_adjust(right=0.85)  # Laisse de la place à droite
cbar_ax = fig.add_axes([0.88, 0.15, 0.03, 0.7])  # [left, bottom, width, height]

# Colorbar
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("Distance (G + W)")
cbar.ax.tick_params(labelsize=12)
cbar.ax.set_yticklabels([f'{vmin:.2f}', '', '', '', f'{vmax:.2f}'])  # Affiche min et max uniquement

plt.show()

for idx, ref in enumerate(references):
    plt.plot(wavelengths, ref, label= f"R-{idx}", lw = 2, alpha = 0.4)

plt.xlabel("wavelength")
plt.ylabel("intensity")
plt.legend()
plt.show()
