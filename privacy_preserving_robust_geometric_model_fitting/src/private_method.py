import numpy as np

from .baseline import preference_multistructure_fit
from .geometry import residual_matrix, sample_candidate_models
from .preference import add_laplace_noise, build_preference_matrix


def private_preference_fit(
    points,
    n_structures,
    model_type='line',
    n_models=160,
    sigma=0.08,
    epsilon=1.0,
    mechanism='DP-P',
    seed=0,
):
    rng = np.random.default_rng(seed)
    candidates = sample_candidate_models(points, model_type, n_models, rng)
    residuals = residual_matrix(points, candidates, model_type)
    preferences = build_preference_matrix(residuals, sigma=sigma)

    if mechanism == 'DP-P':
        private_preferences = add_laplace_noise(preferences, epsilon, sensitivity=1.0, rng=rng)
    elif mechanism == 'DP-S':
        noisy_residuals = residuals + rng.laplace(0.0, 1.0 / max(epsilon, 1e-12), size=residuals.shape)
        private_preferences = build_preference_matrix(np.maximum(noisy_residuals, 0.0), sigma=sigma)
    elif mechanism == 'DP-M':
        eps_half = max(epsilon / 2.0, 1e-12)
        temp_preferences = add_laplace_noise(preferences, eps_half, sensitivity=1.0, rng=rng)
        private_preferences = add_laplace_noise(temp_preferences, eps_half, sensitivity=1.0, rng=rng)
    else:
        raise ValueError(f'Unknown mechanism: {mechanism}')

    return preference_multistructure_fit(
        points,
        n_structures,
        model_type=model_type,
        n_models=n_models,
        sigma=sigma,
        seed=seed,
        preference_matrix=private_preferences,
    )
