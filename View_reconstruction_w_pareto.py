from ngsa2 import *
from loadrec import *
import pickle as pkl

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from tkinter import filedialog
    from Optimiseur import *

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
    
    # Charger les spectres des cibles
    targets = []
    filepath_targets = filedialog.askopenfilenames(title="Sélectionnez les fichiers targets")
    for filename in filepath_targets:
        spectrum = resample_spectra(np.loadtxt(filename).astype(np.double), 
                                    definition=1.0, low_bound=380, high_bound=760)[0]
        targets.append(spectrum)
    targets = np.array(targets)  # targets.shape = (nombre_de_cibles, nombre_de_longueurs)

    # Charger le dictionnaire de données depuis le fichier pickle.

    """
    pickle_file = filedialog.askopenfilename(title='reconstructions manuelles')

    try:
        with open(pickle_file, 'rb') as f:
            logs = pkl.load(f)
    except FileNotFoundError:
        print(f"Fichier '{pickle_file}' non trouvé. Vérifiez le chemin d'accès.")
        logs = {}
    
    """
    savepath = filedialog.askdirectory() # repertoire de sauvegarde

    exts = ['440nm', '480nm', '520nm', '560nm', '600nm', '640nm', '670nm', '730nm', 'PAN']

    P = 1000    # Population
    G = 250     # Generations
    R = 0.05    # Mutations Rate
    C = 0.8     # Cross-over

    gp_size = 5000
    gp_generations = 1000

    choix = int(input('Enter a number : '))

    # Définir la gamme de longueurs d'onde
    wavelength = np.arange(380, 761, 1.0)  # de 380 à 760 nm

    for index_to_load, target in enumerate( targets ):

        if index_to_load == choix:
            pass
        else:
            ext = exts[index_to_load]
            
            # Charger le spectre reconstruit
            spectre = load_reconstructions(logs, data, index=index_to_load)

            dist = dist_KLPD(spectre, target)

            # calcul du front de pareto

            # Lancement de l'optimisation NSGA-II
            pareto_solutions = nsga2_spectra(target, data, 
                                            pop_size= P, num_generations= G, 
                                            crossover_rate= C, mutation_rate= R, distance_functions=[dist_KLPD])
            
            # Pickle pareto front
            with open(f"{savepath}/Pareto_{ext}.pkl", 'wb') as handle:
                pkl.dump(pareto_solutions, handle, protocol=pkl.HIGHEST_PROTOCOL)
            
            reconstructions = {}
            distances = {}

            reconstructions['SAM']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SAM, True, False)])[:, np.newaxis], axis=0)
            reconstructions['SGA']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SGA, True, False)])[:, np.newaxis], axis=0)
            reconstructions['SCA']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SCA, True, False)])[:, np.newaxis], axis=0)
            reconstructions['SID']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SID, True, False)])[:, np.newaxis], axis=0)
            reconstructions['Manhattan']    = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Manhattan, True, False)])[:, np.newaxis], axis=0)
            reconstructions['Euclidienne']  = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Euclidienne, True, False)])[:, np.newaxis], axis=0)
            reconstructions['Chebyshev']    = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Chebyshev, True, False)])[:, np.newaxis], axis=0)

            coeffs_klpd = vega_genetic_algorithm(data, target, gp_size, gp_generations,
                           n_crossover_points= 1, elitism_percentage= 0.01,
                           distances= [(KLPD_Energy, True, False), (KLPD_Shape, True, False)] )
    
            reconstructions['VEGA KLPD'] = np.sum(data * coeffs_klpd[:, np.newaxis], axis=0)

            # Paramètres de l'algorithme
            params = {
                'generations': 500,
                'population_size': 1000,
                'elitism_rate': 0.02,
                'mutation_rate': 0.05,
                'crossover_rate': 1.0
            }
            selection_coeffs = [0.25, 0.75]
            coeffs_new = optimize_coefficients(target, data, params, [KLPD_Energy, KLPD_Shape], selection_coeffs)
            
            reconstructions['MCPGA KLPD'] = np.sum(data * coeffs_new[:, np.newaxis], axis=0)

            for key in reconstructions.keys():
                distances[key] = dist_KLPD(target, reconstructions[key])
            
            alpha = 0.5
            line_width = 2
            mark_size = 5
            
        ################################################################################################################################################################################
            # sauvegarde du front de pareto et des solutions proposé dans l'espace de la distance KLPD
        ################################################################################################################################################################################

            plt.figure(figsize=(16, 9))

            for i, sol in enumerate(pareto_solutions):
                plt.plot(np.log( sol['objectives'][0] + 1 ), np.log( sol['objectives'][1] + 1 ), 'o', color='#ff1a1a', markersize= mark_size, alpha= alpha)

            for i, key in enumerate( reconstructions.keys() ):
                plt.plot(np.log( distances[key][0] + 1 ), np.log( distances[key][1] + 1 ), 'D', markersize= mark_size, alpha= alpha, label= key)

            plt.plot(np.log( dist[0] ), np.log( dist[1] ), '+', color='#000000', markersize= mark_size * 2, label= 'reconstruction de Franck')

            plt.xlabel('KLPD Shape')
            plt.ylabel('KLPD Energy')
            plt.legend(loc='best')
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{savepath}/Distances_w_pareto_{ext}.png")

        ################################################################################################################################################################################
            # sauvegarde des spectres reconstruits ainsi que des spectres extrêmes du front
        ################################################################################################################################################################################

            sol_m = np.sum( data * select_by_sum(pareto_solutions)['chromosome'][:, np.newaxis], axis = 0 )

            plt.figure(figsize=(16, 9))

            plt.fill_between(wavelength, target, alpha= alpha, label='Target')
            plt.plot(wavelength, sol_m, lw=line_width, alpha= alpha, label= 'min sum KLPD')

            for i, key in enumerate( reconstructions.keys() ):
                plt.plot(wavelength, reconstructions[key], lw=line_width, alpha= alpha, label= key)

            plt.plot(wavelength, spectre, color="#000000", lw=line_width, alpha= alpha, label= 'reconstruction franck')

            plt.xlabel(r"$\lambda$ (nm)")
            plt.ylabel('Intensité')
            plt.legend(loc='best')
            plt.grid(alpha=0.25)
            plt.tight_layout()
            plt.savefig(f"{savepath}/Reconstructions_{ext}.png")