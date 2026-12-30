"""Independent, vectorized acquisition functions (no dataset or model I/O)."""
import numpy as np
from scipy.special import ndtr

METHODS = ('EI', 'MPV', 'IVR')


def expected_improvement(mean, variance, incumbent, xi=0.0):
    """Maximization EI, with xi in output units; exact zero-variance limit."""
    mean, variance = np.asarray(mean, float), np.asarray(variance, float)
    if np.any(variance < -1e-10) or xi < 0:
        raise ValueError('Invalid variance or exploration offset')
    sd = np.sqrt(np.maximum(variance, 0))
    delta = mean - incumbent - xi
    result = np.maximum(delta, 0.0)
    mask = sd > 0
    z = delta[mask] / sd[mask]
    result[mask] = delta[mask]*ndtr(z) + sd[mask]*np.exp(-0.5*z*z)/np.sqrt(2*np.pi)
    return np.maximum(result, 0.0)


def maximum_predictive_variance(cov):
    return np.maximum(np.diag(np.asarray(cov, float)), 0.0)


def integrated_variance_reduction(cross_cov, candidate_var, noise_var):
    """Mean latent variance reduction over an equally weighted reference set.

    cross_cov[r,i] = posterior covariance of reference r and candidate i.
    Observation noise is the fitted GPR alpha expressed in output units.
    Hyperparameters and scaling remain fixed during this hypothetical update.
    """
    cross_cov = np.asarray(cross_cov, float)
    candidate_var = np.asarray(candidate_var, float)
    if cross_cov.ndim != 2 or cross_cov.shape[1] != len(candidate_var):
        raise ValueError('Cross-covariance shape mismatch')
    if np.any(candidate_var < -1e-10) or noise_var < 0:
        raise ValueError('Invalid variance')
    denom = np.maximum(candidate_var, 0) + noise_var
    numerator = np.mean(cross_cov**2, axis=0)
    return np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom > 0)


def target_scores(mean, cov, incumbent, target_scale, noise_var, xi_standardized=0.0):
    """Return raw and dimensionless scores for each method independently."""
    if not np.isfinite(target_scale) or target_scale <= 0:
        raise ValueError('Target scale must be positive')
    var = maximum_predictive_variance(cov)
    raw = {
        'EI': expected_improvement(mean, var, incumbent, xi_standardized*target_scale),
        'MPV': var,
        'IVR': integrated_variance_reduction(cov, var, noise_var),
    }
    normalized = {key: value / target_scale**(1 if key == 'EI' else 2)
                  for key, value in raw.items()}
    return raw, normalized
