from pathlib import Path

import numpy as np
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from scipy.special import lambertw, gammaln
import math
import sys

from find_opt_filter import find_min_M
from sampling_num_copies import compute_L_from_q


def compute_C_and_p(x, L):
    """
    Given x and L, calculate
      C(x)   = sum_{l=0}^L [ x^{2l} / (2l)! * sqrt(1 + (x/(2l+1))^2 ) ]
      p_l(x) = (1/C(x)) * [ x^{2l} / (2l)! * sqrt(1 + (x/(2l+1))^2 ) ]
    
    Return (C, [p_0, ..., p_L])
    """
    numerators = [
        x**(2*l) / math.factorial(2*l) * math.sqrt(1 + (x / (2*l + 1))**2)
        for l in range(L+1)
    ]
    C = sum(numerators)
    p = [num / C for num in numerators]
    return C, p

def estimate_statecopy_stats(p, X, quantiles):
    """
    Compute exact mean, std, and specified percentiles of
        Y = 1 + X + 2 * sum_{j=1}^X l_j
    by FFT-based convolution of the PMF of l.

    Parameters
    ----------
    p : array-like of shape (L+1,)
        Probability vector for l ∈ {0,1,…,L}. Must sum to 1.
    X : int
        Number of independent draws of l.
    quantiles : tuple of floats
        List of percentiles to compute (e.g. (25,50,95)).

    Returns
    -------
    exact_mean : float
    exact_std  : float
    *percentile_values : floats
        Values of Y at the requested percentiles, in the same order.
    """
    p = np.asarray(p, dtype=float)
    if not np.isclose(p.sum(), 1.0):
        raise ValueError("Probability vector p must sum to 1.")
    L = p.size - 1
    max_sum = L * X

    n_bits = np.ceil(np.log2(max_sum + 1))
    N = int(2 ** n_bits)

    P = np.fft.rfft(p, n=N)
    S = np.fft.irfft(P**X, n=N)

    pmf = S[: max_sum + 1]
    pmf = np.clip(pmf, 0, None)
    pmf /= pmf.sum()

    k = np.arange(max_sum + 1)

    mu_sum  = np.dot(k, pmf)
    var_sum = np.dot((k - mu_sum) ** 2, pmf)
    exact_mean = 1 + X + 2 * mu_sum
    exact_std  = 2 * np.sqrt(var_sum)

    cdf = np.cumsum(pmf)
    percentile_values = []
    for q in quantiles:
        idx = np.searchsorted(cdf, q / 100.0)
        y_val = 1 + X + 2 * idx
        percentile_values.append(y_val)

    return exact_mean, exact_std, *percentile_values


def output(eta, eps1_init, eps2_init, obs_norm):
    """
    Parameters
    ----------
    eta : float 
        0 < eta < 1/2
    eps1_init, eps2_init : float
        Positive values less than 1
    obs_norm : float
    Delta : float
        Approximation error for virtual DME
    """

    M, coeff_ls, true_eps1, true_eps2 = find_min_M(eta, eps1_init, eps2_init, M_max=200, normalize=True)

    approx_err = (eta/(1-eta)) * 2*obs_norm * ((true_eps2/(1-true_eps1))**2)

    F0 = (coeff_ls[0] + coeff_ls[1:] @ np.cos(np.outer(np.arange(1,M+1),eta)))[0]
    F1 = (coeff_ls[0] + coeff_ls[1:] @ np.cos(np.outer(np.arange(1,M+1),1-eta)))[0]

    meas_overhead = np.e * (obs_norm**2) / ((1-eta)*(F0**2)+eta*(F1**2))**2

    # eps = lambertw(Delta/obs_norm, k=0).real / (2*M*6*M)
    # L = compute_L(eps)
    w = lambertw((0.1*approx_err) / obs_norm, k=0).real
    L = compute_L_from_q(3 / (4 * w))
    C, p = compute_C_and_p(x=1/(4*M), L=L)

    exact_mean, exact_std, a,b,c = estimate_statecopy_stats(p, 8*M*M, (25,50,95))

    return true_eps1, true_eps2, M, approx_err, meas_overhead, exact_mean, exact_std, a, b, c, list(coeff_ls)

def _compute_single(args):

    i, eps1_init, eps2_init, eta, obs_norm = args
    (true_eps1, true_eps2,
     M, approx_err,
     meas_overhead,
     exact_mean,
     exact_std, a, b, c,
     coeff_ls) = output(eta, eps1_init, eps2_init, obs_norm)

    return {
        'i': i,
        'true_eps1': true_eps1,
        'true_eps2': true_eps2,
        'M': M,
        'approx_err': approx_err,
        'meas_overhead': meas_overhead,
        'exact_mean': exact_mean,
        'exact_std': exact_std,
        '25percentile':a,
        '50percentile':b,
        '95percentile':c,
        'coeff_ls': coeff_ls
    }

def run_parallel(
    eta,
    obs_norm,
    eps1_inits,
    eps2_inits,
    max_workers=None
):
    """
    Runs `output` in parallel over lists of initial eps1 and eps2 values.
    Returns a pandas DataFrame with results for each index i.
    """
    # Prepare argument list for each task
    args_list = [
        (i, eps1_inits[i], eps2_inits[i], eta, obs_norm)
        for i in range(len(eps1_inits))
    ]

    # Execute in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_compute_single, args_list))

    # Build DataFrame
    df = pd.DataFrame(results)
    return df




if __name__ == '__main__':

    # parameter definitions
    eta        = 0.40
    obs_norm   = 1.0
    eps2_inits = [1.2**(-j) for j in range(0,50)]
    eps1_inits = [0.05]*len(eps2_inits)

    # Run parallel computations
    df = run_parallel(eta, obs_norm, eps1_inits, eps2_inits)

    # Save results to CSV
    output_path = (
        Path(__file__).resolve().parents[1]
        / "result"
        / "results_coherent_eta40_new.csv"
    )
    df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")



