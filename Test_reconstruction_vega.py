from Optimiseur import *
from tkinter import filedialog
import json
import os


# Define parameters for wavelengths and data
wavelength = np.arange(380, 761, 1.0)  # Wavelength range [380, 760] with step 10

# Load LEDs
data = []

# Extract LED file paths
filepath_leds = filedialog.askopenfilenames(title="Load LEDs")

for filename in filepath_leds:
    data.append( resample_spectra( np.loadtxt(filename).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760 )[0] )

data = np.array(data)

colors = ["#2000ff", "#0020ff", "#0080aa", "#00aa60", "#00ff00", "#80aa00", "#ff0000", "#ee0000", "#aa0000", "#800000"]

target_path = filedialog.askopenfilename()
target = resample_spectra( np.loadtxt(target_path).astype(np.double), definition= 1.0, low_bound= 380, high_bound=760)[0]

#target = np.sum( data * np.random.random( len(filepath_leds) )[:, np.newaxis], axis=0 )

# Define genetic algorithm parameters
pop_size = 2000
n_generations = 500
n_crossover_points = 1
elitism_percentage = 0.005
mutations_rate = 0.05
autostop = False

# Coefficients
coeffs = {}

# Evaluate coefficients using the genetic algorithm for different distance metrics
coeffs['Intersection'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                                    n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                                    distances= [(dist_Intersection, True, False)], stop_if_stable=autostop )

coeffs['Manhattan'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                                    n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                                    distances= [(dist_Manhattan, True, False)], stop_if_stable=autostop )

coeffs['Euclidienne'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                                    n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                                    distances= [(dist_Euclidienne, True, False)], stop_if_stable=autostop )

coeffs['Chebyshev'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                                    n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                                    distances= [(dist_Chebyshev, True, False)], stop_if_stable=autostop )

coeffs['SAM'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                           n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                           distances= [(dist_SAM, True, False)], stop_if_stable=autostop )

coeffs['SGA'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                           n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                           distances= [(dist_SGA, True, False)], stop_if_stable=autostop )

coeffs['SCA'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                           n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                           distances= [(dist_SCA, True, False)], stop_if_stable=autostop )

coeffs['SID'] = genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                           n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                           distances= [(dist_SID, True, False)], stop_if_stable=autostop )

coeffs['KLPD'] = vega_genetic_algorithm(data, target, pop_size, n_generations, mutation_rate= mutations_rate,
                           n_crossover_points=n_crossover_points, elitism_percentage=elitism_percentage,
                           distances= [(KLPD_Energy, True, False), (KLPD_Shape, True, False)] )

# Define plot properties
line_width = 3
opacity = 0.4

predicted = {}

# Predicted values using coefficients and data
predicted['Intersection'] = np.sum(data * coeffs['Intersection'][:, np.newaxis], axis=0)
predicted['Manhattan'] = np.sum(data * coeffs['Manhattan'][:, np.newaxis], axis=0)
predicted['Euclidienne'] = np.sum(data * coeffs['Euclidienne'][:, np.newaxis], axis=0)
predicted['Chebyshev'] = np.sum(data * coeffs['Chebyshev'][:, np.newaxis], axis=0)
predicted['SAM']   = np.sum(data * coeffs['SAM'][:, np.newaxis], axis=0)
predicted['SGA']   = np.sum(data * coeffs['SGA'][:, np.newaxis], axis=0)
predicted['SCA']   = np.sum(data * coeffs['SCA'][:, np.newaxis], axis=0)
predicted['SID']   = np.sum(data * coeffs['SID'][:, np.newaxis], axis=0)
predicted['KLPD']  = np.sum(data * coeffs['KLPD'][:, np.newaxis], axis=0)

# Plot predicted values compared with target
for key in keys:
    plt.figure(figsize=(12, 8))
    plt.fill_between(wavelength, target, alpha= opacity, lw=line_width, label='Target')
    plt.fill_between(wavelength, predicted[key], lw=line_width, alpha=opacity, label=key)

    # Customize plot
    plt.xlabel('Longueur d\'onde (nm)')
    plt.ylabel('Energie (W)')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# Plot predicted values

plt.figure(figsize=(12, 8))
plt.plot(wavelength, target, alpha= opacity, lw=line_width, label='Target')

# Customize plot
plt.xlabel('Longueur d\'onde (nm)')
plt.ylabel('Energie (W)')
plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

 
for key in keys:
    plt.figure(figsize=(12, 8))
    plt.plot(wavelength, predicted[key], lw=line_width, alpha=opacity, label=key)

    # Customize plot
    plt.xlabel('Longueur d\'onde (nm)')
    plt.ylabel('Energie (W)')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# Initialisation des listes pour stocker les valeurs min et max par clé
klpd1 = []
klpd2 = []

# Récupérer les clés (si 'keys' n'est pas déjà une liste, utiliser list(predicted.keys()))
for key in keys:
    klpd_val = KLPD(predicted[key], target)
    klpd1.append(klpd_val[0])
    klpd2.append(klpd_val[1])

# Création des positions pour les barres
x = np.arange(len(keys))   # position des clés sur l'axe des x
width = 0.35               # largeur des barres

# Création de la figure et des axes
fig, ax = plt.subplots(figsize=(12, 8))

# Affichage des barres pour les valeurs min et max
rects1 = ax.bar(x - width/2, klpd1, width, label='Shape', color='skyblue')
rects2 = ax.bar(x + width/2, klpd2, width, label='Energy', color='salmon')

# Personnalisation du graphique
ax.set_ylabel('Value')
ax.set_title("Valeurs KLPD du spectre par clé")
ax.set_xticks(x)
ax.set_xticklabels(keys)
ax.legend(loc='best')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

"""
X = np.arange(n_generations)
# Plot évolution graphs
for key in ['Intersection', 'Manhattan', 'Euclidienne', 'Chebyshev', 'SAM', 'SGA', 'SCA', 'SID', 'KLPD 1', 'KLPD 2']:
    plt.figure(figsize=(12, 8))

    for optimizer in keys:
        plt.plot(X, scores[optimizer][key], lw=line_width, alpha=opacity, label=optimizer)

    # Customize plot
    plt.xlabel('génération')
    plt.ylabel(key)
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
"""