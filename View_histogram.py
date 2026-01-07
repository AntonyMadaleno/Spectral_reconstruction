import numpy as np
import cv2
from lnp import *
from tkinter import filedialog
import matplotlib.pyplot as plt

Images = []

Images.append( cv2.imread( filedialog.askopenfilename(title='imgage 1'), cv2.IMREAD_GRAYSCALE ).astype(np.int64) )
Images.append( cv2.imread( filedialog.askopenfilename(title='imgage 2'), cv2.IMREAD_GRAYSCALE ).astype(np.int64) )

Histograms_LBP = []
Histograms_LTP = []

for image in Images:

    Histograms_LBP.append( LNP( image, [0] ) )
    Histograms_LTP.append( LNP( image, [-4,4] ) )

X_1 = np.arange( len( Histograms_LBP[0] ) )
X_2 = np.arange( len( Histograms_LTP[0] ) )

colors = ["#FF6600", "#00FFAA"]

# Tracer les histogrammes
plt.figure(figsize=(14, 8))

# Histogrammes LBP
for i, hist in enumerate(Histograms_LBP):
    plt.subplot(2, 1, i + 1)
    plt.bar(X_1, hist, color=colors[i], alpha=0.5, width= 1.0)
    plt.title(f"Histogramme LBP - Image {i + 1}")
    plt.xlabel("Bins")
    plt.ylabel("Fréquence")
    plt.grid(axis='y')

plt.ylim(0, max( np.max( Histograms_LBP[0] ), np.max( Histograms_LBP[1] ) ) )

# Ajuster la mise en page et afficher
plt.tight_layout()
plt.show()
plt.close()

########################################################################################
plt.figure(figsize=(14, 8))

# Histogrammes LBP
for i, hist in enumerate(Histograms_LBP):
    plt.bar(X_1, hist, color=colors[i], alpha=0.5, width= 1.0)
    plt.xlabel("Bins")
    plt.ylabel("Fréquence")
    plt.grid(axis='y')

plt.title(f"Histogrammes LBP")
plt.ylim(0, max( np.max( Histograms_LBP[0] ), np.max( Histograms_LBP[1] ) ) )

# Ajuster la mise en page et afficher
plt.tight_layout()
plt.show()
plt.close()

# Histogrammes LTP
for i, hist in enumerate(Histograms_LTP):
    plt.subplot(2, 1, i + 1)
    plt.bar(X_2, hist, color=colors[i], alpha=0.5, width= 1.0)
    plt.title(f"Histogramme LTP - Image {i + 1}")
    plt.xlabel("Bins")
    plt.ylabel("Fréquence")
    plt.grid(axis='y')

plt.ylim(0, max( np.max( Histograms_LTP[0] ), np.max( Histograms_LTP[1] ) ) )

# Ajuster la mise en page et afficher
plt.tight_layout()
plt.show()
plt.close()

########################################################################################
plt.figure(figsize=(14, 8))

# Histogrammes LBP
for i, hist in enumerate(Histograms_LTP):
    plt.bar(X_2, hist, color=colors[i], alpha=0.5, width= 1.0)
    plt.xlabel("Bins")
    plt.ylabel("Fréquence")
    plt.grid(axis='y')

plt.title(f"Histogrammes LTP")
plt.ylim(0, max( np.max( Histograms_LTP[0] ), np.max( Histograms_LTP[1] ) ) )

# Ajuster la mise en page et afficher
plt.tight_layout()
plt.show()
plt.close()