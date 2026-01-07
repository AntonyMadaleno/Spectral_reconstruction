from ngsa2 import *
from loadrec import *
import pickle as pkl
import numpy as np
import matplotlib.colors as mcolors
from matplotlib import rc

rc('font', size=15)          # Default text size
rc('axes', titlesize=20)     # Title font size
rc('axes', labelsize=15)     # Axis label font size
rc('xtick', labelsize=12)    # X-tick label font size
rc('ytick', labelsize=12)    # Y-tick label font size
rc('legend', fontsize=12)    # Legend font size

# Fonction de génération de couleurs distinctes
def generate_distinct_colors(n):
    return [mcolors.hsv_to_rgb((i / n, 1.0, 1.0)) for i in range(n)]

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from tkinter import filedialog, Tk
    from Optimiseur import *

    # Masquer la fenêtre root Tkinter
    root = Tk()
    root.withdraw()

    index = int(input("Entrez l'index : "))
    wavelength = np.arange(380, 761, 1.0)

    # Charger spectres LEDs
    data = []
    files_leds = filedialog.askopenfilenames(title="Sélectionnez les fichiers LED")
    for fn in files_leds:
        spec = resample_spectra(np.loadtxt(fn).astype(np.double), definition=1.0,
                                 low_bound=380, high_bound=760)[0]
        data.append(spec)
    data = np.array(data)

    # Charger spectre cible
    f_target = filedialog.askopenfilename(title="Sélectionnez le fichier target")
    target = resample_spectra(np.loadtxt(f_target).astype(np.double), definition=1.0,
                              low_bound=380, high_bound=760)[0]

    # Paramètres GA
    gp_size = 1000
    gp_gens = 200
    """
    # Reconstructions manuelles
    human_dist = []
    pickle_files = filedialog.askopenfilenames(title='reconstructions manuelles')
    for pf in pickle_files:
        try:
            with open(pf, 'rb') as f:
                logs = pkl.load(f)
        except FileNotFoundError:
            print(f"Fichier '{pf}' non trouvé.")
            continue
        sp = load_reconstructions(logs, data, index)
        human_dist.append(dist_KLPD(sp, target))
    """
    
    # Front de Pareto
    f_pareto = filedialog.askopenfilename(title="pareto front")
    with open(f_pareto, 'rb') as f:
        pareto_solutions = pkl.load(f)
    
    # Générer reconstructions méthodes
    reconstructions = {}
    distances = {}
    methods = [
        ('SAM', dist_SAM), ('Euclidienne', dist_Euclidienne),
        ('KLPD Sum', KLPD_SUM), ('KLPD Shape', KLPD_Shape),
        ('KLPD Energy', KLPD_Energy)
    ]
    for name, func in methods:
        chromo = genetic_algorithm(data, target, gp_size, gp_gens,
                                   distances=[(func, True, False)])
        recon = np.sum(data * chromo[:, np.newaxis], axis=0)
        reconstructions[name] = recon
        distances[name] = dist_KLPD(target, recon)

    # Afficher les distances calculées pour chaque méthode
    print("Distances KLPD pour chaque méthode optimisée :")
    for name, (sh, en) in distances.items():
        print(f"  {name}: Shape = {sh:.4f}, Energy = {en:.4f}")

    
    # Solution NGSA-II spécifique
    sol_m = np.sum(data * select_by_sum(pareto_solutions)['chromosome'][:, np.newaxis], axis=0)
    dist_m = KLPD(sol_m, target)
    print(f"NGSA-II KLPD Min Sum: Shape = {dist_m[0]:.4f}, Energy = {dist_m[1]:.4f}")

    # Tracé compact Pareto
    def plot_compact_pareto(pareto_solutions, dist_m, distances,
                             markersize=5, alpha=0.8):
        fig, ax = plt.subplots(figsize=(6, 6))
        xs = [s['objectives'][0] for s in pareto_solutions]
        ys = [s['objectives'][1] for s in pareto_solutions]
        xmin, xmax = 0, max(xs) * 1.05
        ymin, ymax = 0, max(ys) * 1.05
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        # Points internes
        for x, y in zip(xs, ys):
            ax.plot(x, y, 'o', color='#757575', alpha=0.2,
                    markersize=markersize/2.5)

        # Flèches pour points extrêmes
        def arrow(val, lo, hi, axis):
            if val < lo: return lo, '<' if axis=='x' else '^'
            if val > hi: return hi, '>' if axis=='x' else 'v'
            return None

        for x, y in zip(xs, ys):
            m = arrow(x, xmin, xmax, 'x')
            if m: xpos, sym = m; ax.annotate(sym, (xpos, y), ha='center', va='center')
            m = arrow(y, ymin, ymax, 'y')
            if m: ypos, sym = m; ax.annotate(sym, (x, ypos), ha='center', va='center')

        # NGSA-II
        ax.plot(dist_m[0], dist_m[1], 'o', color='k', markersize=markersize,
                label='NGSA-II KLPD Min Sum')
        # Méthodes
        cols = [mcolors.to_hex(c) for c in generate_distinct_colors(len(distances))]
        for i, (k, d) in enumerate(distances.items()):
            ax.plot(d[0], d[1], 'D', color=cols[i], alpha=alpha,
                    markersize=markersize, label=k)

        ax.set_xlabel('KLPD Shape')
        ax.set_ylabel('KLPD W')
        ax.legend(loc='best')
        ax.grid(alpha=0.2)
        plt.tight_layout()
        plt.show()

    # Affichage front Pareto
    plot_compact_pareto(pareto_solutions, dist_m, distances)
    
    # Tracé des spectres reconstruits
    plt.figure(figsize=(12, 3))
    linestyles = ['--', '-.', ':', (0, (3, 1, 1, 1)), (0, (5, 5))]
    colors = [mcolors.to_hex(c) for c in generate_distinct_colors(len(reconstructions))]
    plt.fill_between(wavelength, target, alpha=0.2, color='black', label='Target')
    for idx, (key, spectrum) in enumerate(reconstructions.items()):
        style = linestyles[idx % len(linestyles)]
        plt.plot(wavelength, spectrum, color=colors[idx], linestyle=style,
                 lw=2, alpha=0.8, label=key)
    plt.xlabel("Longueur d'onde (nm)")
    plt.ylabel('Énergie (W)')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()