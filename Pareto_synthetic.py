from ngsa2 import *
from loadrec import *
import pickle as pkl
from spectra_generator import *

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from tkinter import filedialog
    from Optimiseur import *

    # Définir la gamme de longueurs d'onde
    wavelength = np.arange(400, 801, 10.0)

    # Charger les spectres des LEDs
    data = []
    data.append( generate_gaussian(wavelength, 600, 50, 25.0) + 0.25 )
    data.append( generate_gaussian(wavelength, 600, 50, 50.0) + 0.50 )
    data.append( generate_gaussian(wavelength, 600, 50, 75.0) + 0.75 )
    data.append( generate_gaussian(wavelength, 600, 50, 125.0) + 1.25 )
    data.append( generate_gaussian(wavelength, 600, 50, 150.0) + 1.50 )
    data.append( generate_gaussian(wavelength, 600, 50, 175.0) + 1.75 )
    data = np.array(data)  # data.shape = (nombre_de_LEDs, nombre_de_longueurs)
    
    # Charger les spectres des cibles
    targets = []
    targets.append( generate_gaussian(wavelength, 600, 50, 100.0) + 1.0 )

    P = 1000    # Population
    G = 250     # Generations
    R = 0.05    # Mutations Rate
    C = 0.8     # Cross-over

    gp_size = 2000
    gp_generations = 250

    # Définir la gamme de longueurs d'onde
    wavelength = np.arange(380, 761, 1.0)  # de 380 à 760 nm

    for index_to_load, target in enumerate( targets ):

        # calcul du front de pareto

        # Lancement de l'optimisation NSGA-II
        pareto_solutions = nsga2_spectra(target, data, 
                                            pop_size= P, num_generations= G, 
                                            crossover_rate= C, mutation_rate= R, distance_functions=[dist_KLPD])
            
        reconstructions = {}
        distances = {}

        reconstructions['SAM']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SAM, True, False)])[0][:, np.newaxis], axis=0)
        reconstructions['SGA']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SGA, True, False)])[0][:, np.newaxis], axis=0)
        reconstructions['SCA']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SCA, True, False)])[0][:, np.newaxis], axis=0)
        reconstructions['SID']          = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_SID, True, False)])[0][:, np.newaxis], axis=0)
        reconstructions['Manhattan']    = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Manhattan, True, False)])[0][:, np.newaxis], axis=0)
        reconstructions['Euclidienne']  = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Euclidienne, True, False)])[0][:, np.newaxis], axis=0)
        reconstructions['Chebyshev']    = np.sum(data * genetic_algorithm(data, target, gp_size, gp_generations, distances= [(dist_Chebyshev, True, False)])[0][:, np.newaxis], axis=0)

        for key in reconstructions.keys():
            distances[key] = dist_KLPD(target, reconstructions[key])
            
        alpha = 0.5
        line_width = 2
        colors = ['#ffc61a', '#8cff1a', '#1aff53', '#1affff', '#1a53ff', '#8c1aff', '#ff1ac6']
        mark_size = 5
            
    ################################################################################################################################################################################
        # sauvegarde du front de pareto et des solutions proposé dans l'espace de la distance KLPD
    ################################################################################################################################################################################

        plt.figure(figsize=(16, 9))

        for i, sol in enumerate(pareto_solutions):
            plt.plot(np.log( sol['objectives'][0] + 1 ), np.log( sol['objectives'][1] + 1 ), 'o', color='#ff1a1a', markersize= mark_size, alpha= alpha)

        for i, key in enumerate( reconstructions.keys() ):
            plt.plot(np.log( distances[key][0] + 1 ), np.log( distances[key][1] + 1 ), 'D', color=colors[i], markersize= mark_size, alpha= alpha, label= key)

        plt.xlabel('KLPD G')
        plt.ylabel('KLPD W')
        plt.legend(loc='best')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    ################################################################################################################################################################################
        # sauvegarde des spectres reconstruits ainsi que des spectres extrêmes du front
    ################################################################################################################################################################################

        sol_0 = np.sum( data * select_by_objective(pareto_solutions, 0)['chromosome'][:, np.newaxis], axis = 0 )
        sol_1 = np.sum( data * select_by_objective(pareto_solutions, 1)['chromosome'][:, np.newaxis], axis = 0 )
        sol_m = np.sum( data * select_by_sum(pareto_solutions)['chromosome'][:, np.newaxis], axis = 0 )

        plt.figure(figsize=(16, 9))

        plt.fill_between(wavelength, target, alpha= alpha, label='Target')

        plt.plot(wavelength, sol_m, color='#ff1a1a', lw=line_width, alpha= alpha, label= 'min sum KLPD')

        for i, key in enumerate( reconstructions.keys() ):
            plt.plot(wavelength, reconstructions[key], color=colors[i], lw=line_width, alpha= alpha, label= key)

        plt.xlabel(r"$\lambda$ (nm)")
        plt.ylabel('Intensité')
        plt.legend(loc='best')
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()