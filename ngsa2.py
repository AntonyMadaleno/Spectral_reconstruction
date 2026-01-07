try:
    import cupy as xp
    xp_available = True
except ImportError:
    import numpy as xp
    xp_available = False

import numpy as np
from tqdm import tqdm
from libHSI.HSI_distances import *
from xp_distances import *
from tkinter import filedialog
import matplotlib.pyplot as plt

# Helper: conversion réseau
def to_numpy(arr):
    return arr.get() if xp_available else arr

########################################################################################################################################
# 1. Fonctions d'évaluation et de normalisation
########################################################################################################################################

def normalize(chromosome):
    chrom = xp.asarray(chromosome)
    high = xp.max(chrom)
    low = xp.min(chrom)
    if xp.sum(chrom) == 0:
        return xp.ones_like(chrom) / len(chrom)
    if low < 0.0:
        chrom -= low
        high = xp.max(chrom)
    if high > 1.0:
        chrom = chrom / high
    return chrom

########################################################################################################################################

def evaluate_individual(chromosome, target_spectrum, base_spectra, distance_functions):
    chrom = xp.asarray(chromosome)
    targ = xp.asarray(target_spectrum)
    base = xp.asarray(base_spectra)
    reconstructed = xp.dot(chrom, base)
    objectives = []
    for f in distance_functions:
        # always pass numpy arrays to distance funcs
        t_np = to_numpy(targ)
        r_np = to_numpy(reconstructed)
        res = f(t_np, r_np)
        if np.isscalar(res):
            objectives.append(res)
        else:
            try:
                for val in res:
                    objectives.append(val)
            except TypeError:
                objectives.append(res)
    return xp.array(objectives)


def evaluate_population(population, target_spectrum, base_spectra, distance_functions):
    for indiv in population:
        indiv['objectives'] = evaluate_individual(indiv['chromosome'], target_spectrum, base_spectra, distance_functions)

########################################################################################################################################
# 2. Fonctions NSGA-II
########################################################################################################################################

def dominates(obj1, obj2):
    return xp.all(obj1 <= obj2) and xp.any(obj1 < obj2)


def fast_non_dominated_sort(population):
    S, n, rank = {}, {}, {}
    fronts = [[]]
    pop_size = len(population)
    for p in range(pop_size):
        S[p], n[p] = [], 0
        for q in range(pop_size):
            if p == q: continue
            if dominates(population[p]['objectives'], population[q]['objectives']):
                S[p].append(q)
            elif dominates(population[q]['objectives'], population[p]['objectives']):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    if not fronts[-1]: fronts.pop()
    for idx, r in rank.items():
        population[idx]['rank'] = r
    return fronts


def compute_crowding_distance(front, population):
    if not front: return
    num_obj = len(population[front[0]]['objectives'])
    for idx in front:
        population[idx]['crowding_distance'] = 0
    for o in range(num_obj):
        sorted_f = sorted(front, key=lambda i: population[i]['objectives'][o])
        f_min = population[sorted_f[0]]['objectives'][o]
        f_max = population[sorted_f[-1]]['objectives'][o]
        population[sorted_f[0]]['crowding_distance'] = xp.inf
        population[sorted_f[-1]]['crowding_distance'] = xp.inf
        if f_max - f_min == 0: continue
        for j in range(1, len(sorted_f)-1):
            prev_o = population[sorted_f[j-1]]['objectives'][o]
            next_o = population[sorted_f[j+1]]['objectives'][o]
            population[sorted_f[j]]['crowding_distance'] += (next_o - prev_o) / (f_max - f_min)


def tournament_selection(population):
    i, j = xp.random.choice(len(population), 2, replace=False)
    a, b = population[int(i)], population[int(j)]
    if a['rank'] < b['rank']: return a
    if a['rank'] > b['rank']: return b
    return a if a['crowding_distance'] >= b['crowding_distance'] else b


def crossover(p1, p2, rate):
    c1, c2 = xp.copy(p1), xp.copy(p2)
    if xp.random.rand() < rate:
        alpha = xp.random.rand()
        c1 = alpha * p1 + (1 - alpha) * p2
        c2 = alpha * p2 + (1 - alpha) * p1
    return normalize(c1), normalize(c2)


def mutation(chrom, rate, delta=0.1):
    for i in range(len(chrom)):
        if xp.random.rand() < rate:
            chrom[i] += xp.random.uniform(-delta, delta)
    return normalize(xp.clip(chrom, 0, None))

########################################################################################################################################
# 3. Fonction NSGA-II principale
########################################################################################################################################

def nsga2_spectra(target_spectrum, base_spectra,
                  pop_size=100, num_generations=100,
                  crossover_rate=0.9, mutation_rate=0.1,
                  distance_functions=None, seed=None):
    if seed is not None:
        xp.random.seed(seed)
    if distance_functions is None:
        distance_functions = [dist_Euclidienne, dist_SAM]
    targ = xp.asarray(target_spectrum)
    base = xp.asarray(base_spectra)
    population = []
    for _ in range(pop_size):
        chrom = normalize(xp.random.rand(base.shape[0]))
        population.append({'chromosome': chrom})
    evaluate_population(population, targ, base, distance_functions)

    for _ in tqdm(range(num_generations), desc="Générations"):
        fronts = fast_non_dominated_sort(population)
        for f in fronts:
            compute_crowding_distance(f, population)
        offspring = []
        while len(offspring) < pop_size:
            p1 = tournament_selection(population)['chromosome']
            p2 = tournament_selection(population)['chromosome']
            c1, c2 = crossover(p1, p2, crossover_rate)
            offspring.append({'chromosome': mutation(c1, mutation_rate)})
            if len(offspring) < pop_size:
                offspring.append({'chromosome': mutation(c2, mutation_rate)})
        evaluate_population(offspring, targ, base, distance_functions)
        combined = population + offspring
        fronts = fast_non_dominated_sort(combined)
        new_pop = []
        for f in fronts:
            compute_crowding_distance(f, combined)
            if len(new_pop) + len(f) <= pop_size:
                new_pop.extend([combined[i] for i in f])
            else:
                sorted_f = sorted(f, key=lambda i: combined[i]['crowding_distance'], reverse=True)
                new_pop.extend([combined[i] for i in sorted_f[:pop_size-len(new_pop)]])
                break
        population = new_pop

    fronts = fast_non_dominated_sort(population)
    pareto = [population[i] for i in fronts[0]]
    # conversion back to NumPy
    if xp_available:
        for sol in pareto:
            sol['chromosome'] = to_numpy(sol['chromosome'])
            sol['objectives'] = to_numpy(sol['objectives'])
    return pareto

# Sélection post-optimisation

def select_by_objective(pareto_solutions, objective_index=0):
    best, val = None, float('inf')
    for sol in pareto_solutions:
        if sol['objectives'][objective_index] < val:
            best, val = sol, sol['objectives'][objective_index]
    return best


def select_by_sum(pareto_solutions, objective_weights=None):
    if objective_weights is None:
        objective_weights = np.ones(len(pareto_solutions[0]['objectives']))
    best, val = None, float('inf')
    for sol in pareto_solutions:
        s = sum(sol['objectives'][i] * objective_weights[i] for i in range(len(sol['objectives'])))
        if s < val:
            best, val = sol, s
    return best

########################################################################################################################################
# Exécution en standalone
########################################################################################################################################

if __name__ == "__main__":
    from Optimiseur import resample_spectra

    P, G, R, C = 800, 250, 0.10, 0.90
    wavelength = np.arange(380, 761, 1.0)

    target = resample_spectra(np.loadtxt(filedialog.askopenfilename(title="Target")).astype(np.double),
                               definition=1.0, low_bound=380, high_bound=760)[0]
    specs = [resample_spectra(np.loadtxt(fn).astype(np.double), definition=1.0, low_bound=380, high_bound=760)[0]
             for fn in filedialog.askopenfilenames(title="Fichiers LED")]
    data = np.array(specs)

    pareto = nsga2_spectra(target, data, pop_size=P, num_generations=G,
                            crossover_rate=C, mutation_rate=R,
                            distance_functions=[dist_KLPD])

    best = [np.sum(data * select_by_objective(pareto, i)['chromosome'][:, None], axis=0)
            for i in range(2)]
    best.append(np.sum(data * select_by_sum(pareto, [1,1])['chromosome'][:, None], axis=0))

    with open(filedialog.asksaveasfilename(), 'wb') as fp:
        import pickle; pickle.dump(pareto, fp)

    # Affichage des résultats
    plt.figure(figsize=(12, 8))
    for sol in pareto:
        plt.plot(sol['objectives'][0], sol['objectives'][1], 'ro')
    plt.xlabel('Obj 1'); plt.ylabel('Obj 2'); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

    for recon in best:
        plt.figure(figsize=(12, 8))
        plt.fill_between(wavelength, target, alpha=0.5, lw=4, label='Target')
        plt.plot(wavelength, recon, lw=4, alpha=0.5, label='Reconstruction')
        plt.xlabel('Longueur d\'onde (nm)'); plt.ylabel('Energie (W)'); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
