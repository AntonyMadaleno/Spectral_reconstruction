import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from libHSI.HSI_distances import *
from distances import *
from tqdm import tqdm
from scipy.optimize import lsq_linear

keys = ['Manhattan', 'Euclidienne', 'SAM', 'SGA', 'SCA', 'SID', 'KLPD']

def eval_func(ind, data, target, distance_func, inverse=True, mValued= False, g = 0):
    """
    Évalue un individu en fonction d'une distance donnée.

    Parameters:
        ind (np.ndarray): Individu à évaluer.
        data (np.ndarray): Données utilisées pour le calcul.
        target (np.ndarray): Cible à comparer.
        distance_func (callable): Fonction de distance à utiliser.
                                  Doit accepter deux arguments (vecteurs).
        inverse (bool): Si True, une distance proche de 0 indique une meilleure similarité
                        et la fitness sera la distance elle-même.
                        Si False, la distance sera inversée pour refléter une mesure de fitness.

    Returns:
        float: Score d'évaluation (plus bas est meilleur si `inverse=True`, sinon plus haut est meilleur).
    """

    r = np.sum(data * ind[:, np.newaxis], axis=0)

    # Calcul de la distance entre l'individu et la cible
    distance = distance_func(r, target)
    
    if mValued:
        distance = distance[g % len(distance)]

    # Inverse la distance si nécessaire pour que la fitness soit cohérente
    if inverse:
        fitness = distance  # Plus bas est meilleur
    else:
        fitness = 1 / (distance + 1e-9)  # Évite les divisions par zéro
    
    return fitness

#################################################################################################################################################

def genetic_algorithm(
    data, 
    target, 
    pop_size=250, 
    n_generations=100, 
    mutation_rate=0.05, 
    n_crossover_points=1, 
    elitism_percentage=0.1,
    distances=[(dist_SAM, True, False)],
    keep_scores=False,
    stop_if_stable=True,            # Arrêt anticipé en cas de stabilité (False par défaut)
    max_stable_generations=100      # Nombre de générations consécutives sans amélioration pour considérer la stabilité
):
    """
    Algorithme génétique avec crossover à points multiples et élitisme.
    
    Paramètres:
        data (np.ndarray): Données d'entrée pour la fonction d'évaluation.
        target (np.ndarray): Données cibles pour la fonction d'évaluation.
        pop_size (int): Taille de la population.
        n_generations (int): Nombre de générations.
        mutation_rate (float): Probabilité de mutation pour chaque gène.
        n_crossover_points (int): Nombre de points de crossover lors de la reproduction.
        elitism_percentage (float): Pourcentage des meilleurs individus à préserver.
        distances: liste de tuples pour le calcul des distances (par exemple, (fonction_distance, inversion, multi_valeur)).
        keep_scores (bool): Si True, conserve l'historique des scores.
        stop_if_stable (bool): Si True, arrête l'algorithme dès que la solution se stabilise (aucune amélioration significative).
        max_stable_generations (int): Nombre de générations consécutives sans amélioration pour considérer la stabilité.
    
    Retourne:
        np.ndarray: Le meilleur individu de la population finale.
    """
    import numpy as np
    from tqdm import tqdm

    # Initialisation de la population
    pop = np.random.rand(pop_size, len(data))

    # Initialisation du suivi des scores
    local_scores = {}
    score_keys = ['Intersection', 'Manhattan', 'Euclidienne', 'Chebyshev', 'SAM', 'SGA', 'SCA', 'SID', 'KLPD']
    for dist in score_keys:
        if dist == 'KLPD':
            local_scores[dist + ' 1'] = []
            local_scores[dist + ' 2'] = []
        else:
            local_scores[dist] = []

    # Calcul du nombre d'élites à préserver
    n_elites = max(1, int(pop_size * elitism_percentage))
    
    # Paramètres pour l'arrêt anticipé (early stopping) en cas de stabilité
    best_fitness_ever = np.inf
    stable_generations = 0
    stability_threshold = 1e-6     # Amélioration minimale requise pour considérer que la solution évolue

    for g in tqdm(range(n_generations)):
        # Évaluation de la fitness
        distance = distances[g % len(distances)]
        fitness = np.array([
            eval_func(ind, data, target, distance[0], distance[1], distance[2], g) 
            for ind in pop
        ])

        # Vérification de la stabilité si stop_if_stable est activé
        current_best_fitness = np.min(fitness)
        if current_best_fitness < best_fitness_ever - stability_threshold:
            best_fitness_ever = current_best_fitness
            stable_generations = 0
        else:
            stable_generations += 1

        if stop_if_stable and stable_generations >= max_stable_generations:
            print(f"Arrêt anticipé à la génération {g} : stabilité atteinte (aucune amélioration significative sur {max_stable_generations} générations).")
            break

        # Calcul des poids (meilleure fitness = valeur plus faible)
        epsilon = 1e-9  # Pour éviter la division par zéro
        fitness_weights = 1 / (fitness + epsilon)  # Poids plus élevés pour une fitness faible

        # Normalisation des poids pour obtenir des probabilités
        selection_prob = fitness_weights / np.sum(fitness_weights)

        # Sélection des parents selon ces probabilités
        parent_indices = np.random.choice(
            np.arange(pop_size), size=(pop_size, 2), p=selection_prob
        )
        parents = pop[parent_indices]

        # Tri de la population par fitness et conservation des meilleurs individus (élitisme)
        elite_indices = np.argsort(fitness)[:n_elites]
        elites = pop[elite_indices]

        # Calcul de la meilleure solution (pour le suivi des scores)
        best = np.sum(data * elites[0, :, np.newaxis], axis=0)

        # Suivi des scores pour cette génération
        if keep_scores:
            local_scores['Intersection'].append(dist_Intersection(target, best))
            local_scores['Manhattan'].append(dist_Manhattan(target, best))
            local_scores['Euclidienne'].append(dist_Euclidienne(target, best))
            local_scores['Chebyshev'].append(dist_Chebyshev(target, best))
            local_scores['SAM'].append(dist_SAM(target, best))
            local_scores['SGA'].append(dist_SGA(target, best))
            local_scores['SCA'].append(dist_SCA(target, best))
            local_scores['SID'].append(dist_SID(target, best))
            klpd = dist_KLPD(target, best)
            local_scores['KLPD 1'].append(klpd[0])
            local_scores['KLPD 2'].append(klpd[1])

        # Crossover multi-points
        offspring = np.empty_like(pop)  # Même forme que la population
        for i in range(pop_size - n_elites):
            parent1, parent2 = parents[i]
            crossover_points = sorted(
                np.random.choice(len(data), n_crossover_points, replace=False)
            )
            crossover_points = [0] + crossover_points + [len(data)]

            # Création de l'offspring en alternant entre les parents aux points de crossover
            offspring_chunk = []
            for k in range(len(crossover_points) - 1):
                start, end = crossover_points[k], crossover_points[k + 1]
                if k % 2 == 0:
                    offspring_chunk.append(parent1[start:end])
                else:
                    offspring_chunk.append(parent2[start:end])
            offspring[i] = np.concatenate(offspring_chunk)

        # Mutation
        mutation_mask = np.random.rand(pop_size - n_elites, len(data)) < mutation_rate
        offspring[:pop_size - n_elites][mutation_mask] = np.random.rand(np.sum(mutation_mask))

        # Constitution de la nouvelle population (élites + offspring)
        pop[:n_elites] = elites
        pop[n_elites:] = offspring[:pop_size - n_elites]

    # Évaluation finale de la fitness sur l'ensemble de la population
    final_distance = distances[g % len(distances)]
    final_fitness = np.array([
        eval_func(ind, data, target, final_distance[0], final_distance[1], final_distance[2]) 
        for ind in pop
    ])
    best_index = np.argmin(final_fitness)

    if keep_scores:
        return pop[best_index], local_scores
    return pop[best_index]

#####################################################################################################################################

def recuit_simuler(
    data, 
    target, 
    n_generations=100, 
    initial_temperature=1.0,
    cooling_rate=0.95,          # Facteur multiplicatif servant de "pas de convergence"
    n_annealing_cycles=10, 
    stop_if_stable=False, 
    max_stable_generations=10,  # Nombre d'itérations consécutives sans amélioration pour déclencher l'arrêt
    keep_scores=True,
    distances=[(dist_SAM, True, False)]
):
    """
    Recherche stochastique par recuit simulé.
    
    Paramètres:
        data (np.ndarray): Données d'entrée pour la fonction d'évaluation.
        target (np.ndarray): Données cibles pour la fonction d'évaluation.
        n_generations (int): Nombre d'itérations par cycle de recuit.
        initial_temperature (float): Température initiale.
        cooling_rate (float): Facteur de refroidissement (le pas de convergence) appliqué à chaque itération.
        n_annealing_cycles (int): Nombre de cycles de recuit.
        stop_if_stable (bool): Si True, arrête la recherche dès que la solution se stabilise (aucune amélioration significative sur
                               'max_stable_generations' itérations consécutives).
        max_stable_generations (int): Nombre d'itérations consécutives sans amélioration pour considérer la solution comme stable.
        keep_scores (bool): Si True, sauvegarde l'historique des évaluations intermédiaires, enregistrées à la fin de chaque cycle.
        distances: Liste de tuples définissant la ou les fonctions de distance à utiliser
                   (ex: (fonction_distance, inversion, multi_valeur)).
                   
    Retourne:
        np.ndarray: La meilleure solution trouvée (vecteur de dimension len(data)).
        (optionnel) dict: Historique des scores intermédiaires (si keep_scores est True), enregistré cycle par cycle.
    
    Remarque:
        Cette fonction suppose que les fonctions suivantes existent et sont accessibles :
            - eval_func(solution, data, target, distance_function, inversion, multi_valeur, iteration)
            - dist_Intersection(target, evaluated_solution)
            - dist_Manhattan(target, evaluated_solution)
            - dist_Euclidienne(target, evaluated_solution)
            - dist_Chebyshev(target, evaluated_solution)
            - dist_SAM(target, evaluated_solution)
            - dist_SGA(target, evaluated_solution)
            - dist_SCA(target, evaluated_solution)
            - dist_SID(target, evaluated_solution)
            - dist_KLPD(target, evaluated_solution)   # Doit retourner un tuple (valeur1, valeur2)
        La solution courante est transformée en solution évaluée par : 
            evaluated_solution = np.sum(data * solution[:, np.newaxis], axis=0)
    """
    import numpy as np
    from tqdm import tqdm

    # Initialisation de la solution courante (vecteur de poids dans [0, 1])
    current_solution = np.random.rand(len(data))
    best_solution = current_solution.copy()

    # Choix initial de la fonction de distance
    distance0 = distances[0]
    current_fitness = eval_func(current_solution, data, target, distance0[0], distance0[1], distance0[2], 0)
    best_fitness = current_fitness

    # Initialisation du suivi des scores intermédiaires (enregistrés une fois par cycle)
    local_scores = {}
    score_keys = ['Intersection', 'Manhattan', 'Euclidienne', 'Chebyshev', 
                  'SAM', 'SGA', 'SCA', 'SID', 'KLPD']
    for key in score_keys:
        if key == 'KLPD':
            local_scores[key + ' 1'] = []
            local_scores[key + ' 2'] = []
        else:
            local_scores[key] = []

    # Paramètres pour l'arrêt anticipé
    stable_iterations = 0
    stability_threshold = 1e-6  # Amélioration minimale exigée pour réinitialiser le compteur de stabilité

    iteration_counter = 0
    stop_flag = False

    # Boucle sur les cycles de recuit simulé
    for cycle in range(n_annealing_cycles):
        # Réinitialisation de la température à chaque cycle
        current_temperature = initial_temperature
        
        # Boucle sur les itérations du cycle courant
        for generation in tqdm(range(n_generations), desc=f"Cycle {cycle+1}/{n_annealing_cycles}"):
            iteration_counter += 1

            # Sélection d'une fonction de distance en fonction de l'itération
            distance = distances[iteration_counter % len(distances)]
            
            # Évaluation de la solution courante
            current_fitness = eval_func(current_solution, data, target, distance[0], distance[1], distance[2], iteration_counter)
            
            # Génération d'un voisin par perturbation (ajout d'un bruit gaussien)
            neighbor = current_solution + np.random.normal(0, 0.1, size=current_solution.shape)
            neighbor = np.clip(neighbor, 0, 1)  # S'assurer que le voisin reste dans [0,1]
            neighbor_fitness = eval_func(neighbor, data, target, distance[0], distance[1], distance[2], iteration_counter)
            
            # Calcul de la différence (objectif à minimiser)
            delta = neighbor_fitness - current_fitness
            
            # Décision d'acceptation du voisin (règle de Metropolis)
            if delta < 0 or np.random.rand() < np.exp(-delta / current_temperature):
                # Acceptation du voisin
                current_solution = neighbor
                current_fitness = neighbor_fitness
                # Mise à jour de la meilleure solution globale si amélioration significative
                if neighbor_fitness < best_fitness - stability_threshold:
                    best_solution = neighbor.copy()
                    best_fitness = neighbor_fitness
                    stable_iterations = 0
                else:
                    stable_iterations += 1
            else:
                stable_iterations += 1

            # Mise à jour de la température selon le facteur de refroidissement
            current_temperature *= cooling_rate

            # Arrêt anticipé en cas de stabilité prolongée
            if stop_if_stable and stable_iterations >= max_stable_generations:
                print(f"Arrêt anticipé à l'itération {iteration_counter} : stabilité atteinte (aucune amélioration significative sur {max_stable_generations} itérations).")
                stop_flag = True
                break
        if stop_flag:
            break

        # À la fin du cycle, enregistrement des scores de la meilleure solution obtenue durant ce cycle.
        if keep_scores:
            evaluated_best = np.sum(data * best_solution[:, np.newaxis], axis=0)
            local_scores['Intersection'].append(dist_Intersection(target, evaluated_best))
            local_scores['Manhattan'].append(dist_Manhattan(target, evaluated_best))
            local_scores['Euclidienne'].append(dist_Euclidienne(target, evaluated_best))
            local_scores['Chebyshev'].append(dist_Chebyshev(target, evaluated_best))
            local_scores['SAM'].append(dist_SAM(target, evaluated_best))
            local_scores['SGA'].append(dist_SGA(target, evaluated_best))
            local_scores['SCA'].append(dist_SCA(target, evaluated_best))
            local_scores['SID'].append(dist_SID(target, evaluated_best))
            klpd = dist_KLPD(target, evaluated_best)
            local_scores['KLPD 1'].append(klpd[0])
            local_scores['KLPD 2'].append(klpd[1])

    # Retour de la meilleure solution trouvée (et de l'historique des scores, le cas échéant)
    if keep_scores:
        return best_solution, local_scores
    return best_solution



#####################################################################################################################################

def descente_gradient(
    data, 
    target, 
    n_iterations=100, 
    step_size=0.01,
    stop_if_stable=False, 
    max_stable_iterations=10,  # Nombre d'itérations consécutives sans amélioration pour considérer la solution comme stable
    keep_scores=True,
    distances=[(dist_SAM, True, False)]
):
    """
    Optimisation par descente de gradients.
    
    Paramètres:
        data (np.ndarray): Données d'entrée pour la fonction d'évaluation.
        target (np.ndarray): Données cibles pour la fonction d'évaluation.
        n_iterations (int): Nombre d'itérations de la descente de gradients.
        step_size (float): Valeur du pas (learning rate) pour la mise à jour des coefficients.
        stop_if_stable (bool): Si True, arrête l'optimisation dès que la solution se stabilise (aucune amélioration significative sur
                               'max_stable_iterations' itérations consécutives).
        max_stable_iterations (int): Nombre d'itérations consécutives sans amélioration pour considérer la solution comme stable.
        keep_scores (bool): Si True, sauvegarde l'historique des évaluations intermédiaires.
        distances: Liste de tuples définissant la ou les fonctions de distance à utiliser
                   (ex: (fonction_distance, inversion, multi_valeur)).
                   
    Retourne:
        np.ndarray: La meilleure solution trouvée (vecteur de dimension len(data)).
        (optionnel) dict: Historique des scores intermédiaires (si keep_scores est True).
    
    Remarque:
        Cette fonction suppose que les fonctions suivantes existent et sont accessibles :
            - eval_func(solution, data, target, distance_function, inversion, multi_valeur, iteration)
            - dist_Intersection(target, evaluated_solution)
            - dist_Manhattan(target, evaluated_solution)
            - dist_Euclidienne(target, evaluated_solution)
            - dist_Chebyshev(target, evaluated_solution)
            - dist_SAM(target, evaluated_solution)
            - dist_SGA(target, evaluated_solution)
            - dist_SCA(target, evaluated_solution)
            - dist_SID(target, evaluated_solution)
            - dist_KLPD(target, evaluated_solution)   # Doit retourner un tuple (valeur1, valeur2)
        La solution courante est transformée en solution évaluée par : 
            evaluated_solution = np.sum(data * solution[:, np.newaxis], axis=0)
    """

    # Initialisation de la solution (vecteur de poids dans [0, 1])
    current_solution = np.random.rand(len(data))
    best_solution = current_solution.copy()

    # Choix initial de la fonction de distance
    distance0 = distances[0]
    current_fitness = eval_func(current_solution, data, target, distance0[0], distance0[1], distance0[2], 0)
    best_fitness = current_fitness

    # Initialisation du suivi des scores intermédiaires
    local_scores = {}
    score_keys = ['Intersection', 'Manhattan', 'Euclidienne', 'Chebyshev', 
                  'SAM', 'SGA', 'SCA', 'SID', 'KLPD']
    for key in score_keys:
        if key == 'KLPD':
            local_scores[key + ' 1'] = []
            local_scores[key + ' 2'] = []
        else:
            local_scores[key] = []

    stable_iterations = 0
    stability_threshold = 1e-6  # Amélioration minimale exigée pour considérer l'itération comme non contributive
    epsilon = 1e-8             # Pas pour l'approximation des dérivées par différences finies

    for iteration in tqdm(range(n_iterations), desc="Descente de gradients"):
        # Sélection d'une fonction de distance (cycle si plusieurs sont fournies)
        distance = distances[iteration % len(distances)]
        
        # Évaluation de la solution courante
        current_fitness = eval_func(current_solution, data, target, distance[0], distance[1], distance[2], iteration)
        
        # Approximation du gradient par différences finies
        grad = np.zeros_like(current_solution)
        for i in range(len(current_solution)):
            solution_perturb = current_solution.copy()
            solution_perturb[i] += epsilon
            f_perturb = eval_func(solution_perturb, data, target, distance[0], distance[1], distance[2], iteration)
            grad[i] = (f_perturb - current_fitness) / epsilon
        
        # Mise à jour de la solution par descente de gradients
        new_solution = current_solution - step_size * grad
        new_solution = np.clip(new_solution, 0, 1)  # S'assurer que les coefficients restent dans [0, 1]
        new_fitness = eval_func(new_solution, data, target, distance[0], distance[1], distance[2], iteration)
        
        # Vérification de l'amélioration
        if new_fitness < best_fitness - stability_threshold:
            best_solution = new_solution.copy()
            best_fitness = new_fitness
            stable_iterations = 0
        else:
            stable_iterations += 1
        
        current_solution = new_solution

        # Sauvegarde des scores intermédiaires (évaluation de la meilleure solution actuelle)
        if keep_scores:
            evaluated_best = np.sum(data * best_solution[:, np.newaxis], axis=0)
            local_scores['Intersection'].append(dist_Intersection(target, evaluated_best))
            local_scores['Manhattan'].append(dist_Manhattan(target, evaluated_best))
            local_scores['Euclidienne'].append(dist_Euclidienne(target, evaluated_best))
            local_scores['Chebyshev'].append(dist_Chebyshev(target, evaluated_best))
            local_scores['SAM'].append(dist_SAM(target, evaluated_best))
            local_scores['SGA'].append(dist_SGA(target, evaluated_best))
            local_scores['SCA'].append(dist_SCA(target, evaluated_best))
            local_scores['SID'].append(dist_SID(target, evaluated_best))
            klpd = dist_KLPD(target, evaluated_best)
            local_scores['KLPD 1'].append(klpd[0])
            local_scores['KLPD 2'].append(klpd[1])
        
        if stop_if_stable and stable_iterations >= max_stable_iterations:
            print(f"Arrêt anticipé à l'itération {iteration+1} : stabilité atteinte (aucune amélioration significative sur {max_stable_iterations} itérations).")
            break

    if keep_scores:
        return best_solution, local_scores
    return best_solution

######################################################################################################################################

def pseudo_inversion(data, target):
    """
    Optimisation par pseudo-inversion de matrice avec contrainte sur les coefficients (doivent être compris entre 0 et 1)
    pour la reconstruction d'un spectre cible.

    Paramètres:
        data (np.ndarray): Matrice des spectres LED, de taille (n_LEDs, n_longueurs).
        target (np.ndarray): Vecteur du spectre cible, de taille (n_longueurs,).

    Retourne:
        np.ndarray: Vecteur des coefficients optimaux (de taille n_LEDs) qui minimisent l'erreur quadratique
                    sous la contrainte que chaque coefficient est dans [0, 1].
    """

    # Construction de la matrice A dont les colonnes sont les spectres LED
    A = data.T  # A de taille (n_longueurs, n_LEDs)

    # Résolution du problème des moindres carrés avec bornes : 0 <= coeff <= 1
    result = lsq_linear(A, target, bounds=(0, 1))
    coeff = result.x
    return coeff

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

def vega_genetic_algorithm(
    data, 
    target, 
    pop_size=250, 
    n_generations=100, 
    mutation_rate=0.05, 
    n_crossover_points=1, 
    elitism_percentage=0.1, 
    distances=[(dist_SAM, True, False), (dist_Manhattan, True, False), (dist_Euclidienne, True, False)],
):
    """
    Implémente l'algorithme génétique VEGA (Vector Evaluated Genetic Algorithm) pour un problème multi-objectif.
    
    Paramètres:
        data (np.ndarray): Données d'entrée pour la fonction d'évaluation.
        target (np.ndarray): Données cibles pour la fonction d'évaluation.
        pop_size (int): Taille de la population.
        n_générations (int): Nombre de générations.
        mutation_rate (float): Probabilité de mutation pour chaque gène.
        n_crossover_points (int): Nombre de points de crossover lors de la reproduction.
        elitism_percentage (float): Pourcentage des meilleurs individus à préserver.
        distances (list): Liste de tuples contenant les fonctions de distance et leurs paramètres 
                          sous la forme (fonction_distance, inverse, mValued).
    
    Retourne:
        np.ndarray: Le meilleur individu de la population finale.
    """
    
    # Initialisation de la population avec des valeurs aléatoires
    pop = np.random.rand(pop_size, len(data))
    
    # Calcul du nombre d'élites à conserver
    n_elites = max(1, int(pop_size * elitism_percentage))
    
    # Boucle principale sur les générations
    for g in tqdm(range(n_generations)):
        # Division de la population en sous-groupes, un par critère de distance
        # Attention : si pop_size n'est pas divisible par le nombre de distances,
        # certains individus peuvent ne pas être pris en compte dans ce découpage.
        sub_pop_size = pop_size // len(distances)
        selection_probs_list = []
        
        # Pour chaque critère, on évalue la fitness sur le sous-groupe correspondant
        for i, distance in enumerate(distances):
            # Extraction du sous-groupe
            sub_pop = pop[i * sub_pop_size : (i + 1) * sub_pop_size]
            
            # Évaluation de la fitness pour chaque individu du sous-groupe avec le critère courant
            fitness = np.array([
                eval_func(ind, data, target, distance[0], distance[1], distance[2])
                for ind in sub_pop
            ])
            
            # On inverse la fitness pour que des valeurs faibles correspondent à une meilleure performance
            fitness_modified = 1 / (fitness + 1e-9)
            # Calcul des probabilités de sélection pour le sous-groupe
            selection_prob = fitness_modified / np.sum(fitness_modified)
            selection_probs_list.append(selection_prob)
        
        # Fusion des probabilités de sélection de tous les sous-groupes en un vecteur global
        # Ce vecteur est de taille pop_size et somme à 1.
        selection_all = np.concatenate(selection_probs_list)
        selection_all = np.where(selection_all <= 0.0, 1e-12, selection_all)
        selection_final = selection_all / np.sum(selection_all)

        
        # Sélection des parents pour le crossover : on tire pop_size paires d'indices
        # en utilisant la distribution de probabilités globale.
        parent_indices = np.random.choice(np.arange(pop_size), size=(pop_size, 2), p=selection_final)
        parents = pop[parent_indices]
        
        # Sélection par élitisme : conservation des meilleurs individus 
        # (ceux ayant les meilleures probabilités globales de sélection).
        elite_indices = np.argsort(selection_final)[:n_elites]
        elites = pop[elite_indices]
        
        # Création du tableau pour les descendants (offspring)
        offspring = np.empty_like(pop)
        for i in range(pop_size - n_elites):
            parent1, parent2 = parents[i]
            # Définition des points de crossover de manière aléatoire
            crossover_points = sorted(np.random.choice(len(data), n_crossover_points, replace=False))
            # Ajout des bornes 0 et len(data) pour faciliter le découpage
            crossover_points = [0] + crossover_points + [len(data)]
            
            # Construction de l'enfant en alternant les segments des deux parents
            offspring_chunk = []
            for k in range(len(crossover_points) - 1):
                start, end = crossover_points[k], crossover_points[k + 1]
                if k % 2 == 0:
                    offspring_chunk.append(parent1[start:end])
                else:
                    offspring_chunk.append(parent2[start:end])
            offspring[i] = np.concatenate(offspring_chunk)
        
        # Mutation aléatoire sur les gènes des descendants (hors élites)
        mutation_mask = np.random.rand(pop_size - n_elites, len(data)) < mutation_rate
        # Les valeurs mutées sont remplacées par des nombres aléatoires
        offspring[:pop_size - n_elites][mutation_mask] = np.random.rand(np.sum(mutation_mask))
        
        # Mise à jour de la population avec les élites et les descendants
        pop[:n_elites] = elites
        pop[n_elites:] = offspring[:pop_size - n_elites]
    
    # Calcul de la fitness finale en sommant les évaluations sur tous les critères
    final_fitness_scores = np.zeros(pop_size)
    for distance in distances:
        fitness_scores = np.array([
            eval_func(ind, data, target, distance[0], distance[1], distance[2])
            for ind in pop
        ])
        final_fitness_scores += fitness_scores
    
    # Sélection de l'individu ayant le score total minimal (meilleure solution globale)
    best_index = np.argmin(final_fitness_scores)
    
    return pop[best_index]

######################################################################################################################################

def optimize_coefficients(reference_curve, curves_list, algo_params, distance_functions, selection_coefficients):
    """
    Optimisation par algorithme génétique (inspiré de VEGA) pour approximer une courbe de référence.
    
    Paramètres :
      - reference_curve : numpy array 1D représentant la courbe de référence.
      - curves_list     : numpy array 2D de forme (n_courbes, n_points) contenant la liste de courbes.
                          Les coefficients appliqués aux courbes (pour la combinaison linéaire)
                          sont indépendants et simplement contraints dans [0,1] (ils ne sont pas normalisés pour
                          que leur somme soit égale à 1).
      - algo_params     : dictionnaire contenant les paramètres de l'algorithme :
          * 'generations'      : nombre de générations.
          * 'population_size'  : taille de la population.
          * 'elitism_rate'     : taux d'élitisme (entre 0 et 1).
          * 'mutation_rate'    : taux de mutation (entre 0 et 1).
          * 'mutation_scale'   : écart-type de la mutation (exemple : 0.1).
          * 'crossover_rate'   : taux de croisement (entre 0 et 1).
      - distance_functions : liste de fonctions de distance. Chacune prend en entrée (reference_curve, candidate_curve)
                             et renvoie une valeur (plus faible est meilleur).
      - selection_coefficients : liste de coefficients pour combiner les probabilités de sélection issues de 
                                 l'évaluation des distances. Ces coefficients doivent être normalisés pour que leur somme
                                 soit égale à 1 (sinon ils seront normalisés).
      
    Retourne :
      - Un numpy array 1D correspondant aux coefficients optimisés, chacun étant dans [0,1].
    """
    
    # Nombre de coefficients à optimiser = nombre de courbes dans curves_list
    n_coeff = curves_list.shape[0]
    
    # Paramètres de l'algorithme
    n_gen           = algo_params.get('generations', 50)
    pop_size        = algo_params.get('population_size', 100)
    elitism_rate    = algo_params.get('elitism_rate', 0.1)
    mutation_rate   = algo_params.get('mutation_rate', 0.05)
    crossover_rate  = algo_params.get('crossover_rate', 0.7)
    
    # Normalisation des coefficients de sélection pour combiner les scores si nécessaire
    selection_coefficients = np.array(selection_coefficients, dtype=float)
    if np.abs(selection_coefficients.sum() - 1) > 1e-6:
        selection_coefficients = selection_coefficients / selection_coefficients.sum()
    
    # Fonction pour évaluer un individu : renvoie une fitness globale (plus élevé = meilleur)
    def evaluate_individual(individual):
        # Calcul de la courbe candidate : combinaison linéaire pondérée sans normalisation des coefficients
        candidate_curve = np.dot(individual, curves_list)
        # Calcul des distances pour chaque fonction
        distances = np.array([f(reference_curve, candidate_curve) for f in distance_functions])
        # Transformation : plus la distance est faible, meilleure est la performance.
        # On peut utiliser par exemple fitness = 1/(1+distance) pour éviter la division par zéro.
        fitnesses = 1.0 / (1.0 + distances)
        # Combinaison des fitnesses avec les coefficients de sélection
        return fitnesses

    # Initialisation de la population aléatoire dans [0,1] pour chacun des coefficients
    population = np.random.rand(pop_size, n_coeff)
    
    n_elite = max(1, int(elitism_rate * pop_size))
    
    # Boucle principale sur les générations
    for gen in tqdm( range(n_gen) ):
        # Calcul des fitness pour tous les individus
        fitness_vals = np.array([evaluate_individual(ind) for ind in population])
        
        # Calcul des probabilités de sélection (roulette) pour chaque individu
        # Pour éviter des problèmes de division par zéro, on ajoute un petit epsilon.
        epsilon = 1e-10
        selection_prob_uncombined = (fitness_vals + epsilon) / (fitness_vals.sum() + epsilon)
        selection_prob = np.dot(selection_prob_uncombined, selection_coefficients)

        if np.sum(selection_prob) != 1.0:
            selection_prob = selection_prob / np.sum(selection_prob)
        
        # Sélection des élites par roulette biaisée (selon la probabilité de sélection)
        elite_indices = np.random.choice(np.arange(pop_size), size=n_elite, replace=False, p=selection_prob)
        elites = population[elite_indices].copy()
        
        # Création d'une nouvelle population
        new_population = []
        
        # On garde les élites
        for ind in elites:
            new_population.append(ind)
        
        # Génération des autres individus par sélection, croisement et mutation
        while len(new_population) < pop_size:
            # Sélection de deux parents par roulette biaisée
            parents_idx = np.random.choice(np.arange(pop_size), size=2, replace=False, p=selection_prob)
            parent1, parent2 = population[parents_idx]

            # Crossover en single-point crossover
            if np.random.rand() < crossover_rate:
                point = np.random.randint(1, n_coeff)  # Point de coupure
                child = np.concatenate([parent1[:point], parent2[point:]])
            else:
                # Pas de crossover : on copie un parent aléatoire
                child = parent1.copy() if np.random.rand() < 0.5 else parent2.copy()
            
            # Mutation : pour chaque coefficient, possibilité de mutation
            for i in range(n_coeff):
                if np.random.rand() < mutation_rate:
                    child[i] = np.random.random()
                    
            new_population.append(child)
        
        # Passage à la génération suivante
        population = np.array(new_population)
    
    # A la fin, on renvoie l'individu avec la meilleure fitness de la dernière génération
    final_fitness = np.array([evaluate_individual(ind) for ind in population])
    # Calcul des probabilités de sélection (roulette) pour chaque individu
    # Pour éviter des problèmes de division par zéro, on ajoute un petit epsilon.
    epsilon = 1e-10
    final_selection_prob = (final_fitness + epsilon) / (final_fitness.sum() + epsilon)
    final_selection_prob = np.dot(final_selection_prob, selection_coefficients)
    best_index = np.argmax(final_selection_prob)
    best_individual = population[best_index]
    
    return best_individual