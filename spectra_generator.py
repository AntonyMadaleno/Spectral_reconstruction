import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from tqdm import tqdm

# Fonction pour générer une gaussienne
def generate_gaussian(waves, center, fwhm, amplitude):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return amplitude * np.exp(-0.5 * ((waves - center) / sigma) ** 2)

# Random spectra generator
def generate_rand_spectra(waves, energy = 1000.0, complexity = 128):

    width = waves.max() - waves.min()
    spectra = generate_gaussian( waves, center = np.random.random() * width + waves.min, fwhm= np.random.random() * width / 2, amplitude = np.random.random() * energie / complexity )

    for i in range(1, complexity):
        spectra += generate_gaussian( waves, center = np.random.random() * width + waves.min, fwhm= np.random.random() * width / 2, amplitude = np.random.random() * energie / complexity )

    spectra = ( energy * spectra ) / np.trapz(spectra)

def resample_spectrum(original_wavelengths, spectrum, target_wavelengths):
    interp = interp1d(original_wavelengths, spectrum, axis=0, bounds_error=False, fill_value=0)
    return interp(target_wavelengths)

def generate_chroma_spectra(waves, chroma, std_observer, energy=1.0,
                            max_step=10000, population_size=1000,
                            elite_frac=0.05, tournament_k=3,
                            mutation_rate=0.2, mutation_scale=0.1,
                            tol=1e-4, rng=None):
    """
    Génère un spectre (SPD) défini sur `waves` ayant la chromaticité cible `chroma` = (x,y)
    selon un observateur standard fourni par le CSV `std_observer`.

    Paramètres principaux :
    - waves: 1D array-like de longueurs d'onde (nm), monotone croissant.
    - chroma: tuple (x_target, y_target) chromaticity coordinates.
    - std_observer: chemin vers CSV du standard observer (colonnes: wavelength, cmf1, cmf2, cmf3)
    - energy: intégrale (L1 approximée) visée du spectre final (float).
    - max_step: nombre maximal de générations.
    - population_size: nombre d'individus par génération.
    - elite_frac: fraction de la population conservée telle quelle (élite).
    - tournament_k: taille du tournoi pour la sélection.
    - mutation_rate: probabilité de muter chaque individu (après crossover).
    - mutation_scale: écart-type relatif (par rapport à l'énergie / à l'amplitude) de la mutation.
    - tol: tolérance d'arrêt sur la distance chromatique.
    - rng: numpy RandomState ou None.

    Retour:
    - best_spectrum: 1D numpy array, SPD définie sur `waves`, intégrée (approx) égale à `energy`.
    """

    if rng is None:
        rng = np.random.default_rng()

    waves = np.asarray(waves)
    n_w = waves.size
    x_target, y_target = chroma

    # --- load and resample CMFs (assume file has wavelength + 3 columns for CMFs) ---
    observer = pd.read_csv(std_observer, header=None).values
    # resample_spectrum must be defined elsewhere and return values on `waves`
    cmfs = np.vstack([resample_spectrum(observer[:, 0], observer[:, i], waves)
                      for i in range(1, 4)])  # shape (3, n_w)

    # integration weights (approximation) using gradient -> handles non-uniform steps
    dw = np.gradient(waves)  # shape (n_w,)
    weighted_cmfs = cmfs * dw  # shape (3, n_w)

    # helper: compute XYZ and chromaticity for a batch of SPDs
    def batch_XYZ_chroma(spds):
        # spds shape (N, n_w)
        # XYZ = spds @ (cmf * dw).T
        XYZ = spds @ weighted_cmfs.T  # shape (N,3)
        X = XYZ[:, 0]; Y = XYZ[:, 1]; Z = XYZ[:, 2]
        denom = (X + Y + Z)
        # avoid divide by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            x = np.where(denom > 0, X / denom, 0.0)
            y = np.where(denom > 0, Y / denom, 0.0)
        return XYZ, x, y

    # helper: normalize SPD to match target energy using same integration approx
    def normalize_to_energy(spd, energy_value):
        # spd shape (..., n_w)
        # integrated energy approx:
        total = np.sum(spd * dw, axis=-1)  # shape (...)
        # avoid zero
        total = np.where(total == 0, 1e-12, total)
        scale = energy_value / total
        return spd * scale[..., np.newaxis]

    # --- initialize population: non-negative random spectra (exponential to bias small values) ---
    pop = rng.exponential(scale=0.2, size=(population_size, n_w)).astype(float)
    pop = normalize_to_energy(pop, energy)

    # evaluate initial population
    XYZ_pop, x_pop, y_pop = batch_XYZ_chroma(pop)
    fitness = np.sqrt((x_pop - x_target)**2 + (y_pop - y_target)**2)  # lower better

    best_idx = np.argmin(fitness)
    best_spec = pop[best_idx].copy()
    best_fit = fitness[best_idx]

    # early exit if already good
    if best_fit <= tol:
        return normalize_to_energy(best_spec, energy)

    n_elite = max(1, int(np.ceil(elite_frac * population_size)))

    for gen in tqdm(range(int(max_step))):
        # --- elitism: keep top n_elite ---
        elite_idx = np.argsort(fitness)[:n_elite]
        new_pop = pop[elite_idx].copy()

        # --- fill the rest by selection + crossover + mutation ---
        while new_pop.shape[0] < population_size:
            # tournament selection function
            def tournament_select():
                inds = rng.integers(0, population_size, size=tournament_k)
                best = inds[np.argmin(fitness[inds])]
                return best

            p1 = pop[tournament_select()]
            p2 = pop[tournament_select()]

            # crossover: random convex combination (blend)
            alpha = rng.random(size=(1, n_w))
            child = alpha * p1 + (1 - alpha) * p2

            # mutation: with some prob add gaussian noise (relative to typical amplitude)
            if rng.random() < mutation_rate:
                # mutation amplitude scaled by mutation_scale * (energy / n_w) as rough amplitude
                amp = mutation_scale * (energy / float(n_w))
                noise = rng.normal(loc=0.0, scale=amp, size=n_w)
                child = child + noise
                # ensure non-negative
                child = np.clip(child, 0.0, None)

            # normalize child energy
            child = normalize_to_energy(child[np.newaxis, :], energy)[0]
            new_pop = np.vstack([new_pop, child])

        pop = new_pop[:population_size]

        # evaluate
        XYZ_pop, x_pop, y_pop = batch_XYZ_chroma(pop)
        fitness = np.sqrt((x_pop - x_target)**2 + (y_pop - y_target)**2)

        gen_best_idx = np.argmin(fitness)
        gen_best_fit = fitness[gen_best_idx]
        if gen_best_fit < best_fit:
            best_fit = gen_best_fit
            best_spec = pop[gen_best_idx].copy()

        # optional early stop
        if best_fit <= tol:
            break

    return normalize_to_energy(best_spec, energy)