from pathlib import Path

import numpy as np
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from sampling_num_copies import preprocessing, statistics_mu
from find_opt_filter import find_min_M

def compute_eps2(eps1, eta, Delta, obs_norm):
    """
    Compute eps2 from eps1 according to:
      eps2 = -((1-eta)/eta)*(Delta/(2*obs_norm+Delta))*eps1
             + ((1-eta)/eta)*(Delta/(2*obs_norm+Delta))
    """
    factor = ((1 - eta) / eta) * (Delta / (2 * obs_norm + Delta))
    return -factor * eps1 + factor

def output(eta, eps1_init, eps2_init, obs_norm, num_trials):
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
    num_trials : int
        Number of Monte Calro trials to estimate num. state copies
    """

    M, coeff_ls, true_eps1, true_eps2 = find_min_M(eta, eps1_init, eps2_init, M_max=100, normalize=False)

    denom = (1 - true_eps1) * (1 - eta) - true_eps2 * eta

    approx_err = eta * 2*obs_norm * true_eps2 / denom

    Ek_ls, Lk_ls, upVar, expected_copies = preprocessing(coeff_ls, 0.1*approx_err, obs_norm)

    F0 = (coeff_ls[0] + coeff_ls[1:] @ np.cos(np.outer(np.arange(1,M+1),eta)))[0]
    F1 = (coeff_ls[0] + coeff_ls[1:] @ np.cos(np.outer(np.arange(1,M+1),-eta+1)))[0]

    meas_overhead = upVar / ((1-eta)*(F0)+eta*(F1))**2

    sample_mean, sample_std, unique_ks, counts, mus = statistics_mu(num_trials, coeff_ls, Ek_ls, Lk_ls, obs_norm)
    # a,b,c = np.percentile(mus, [25,50,95])
    a, b, c = np.percentile(mus, [25, 50, 95], method="inverted_cdf")

    product_cost = meas_overhead*expected_copies

    return true_eps1, true_eps2, M, approx_err, meas_overhead, expected_copies, product_cost, sample_mean, sample_std, a, b, c, list(coeff_ls)


def _run_task(params):
    approx_err, ref_eps1, eta, obs_norm, num_trials = params
    # Compute corresponding ref_eps2
    ref_eps2 = compute_eps2(ref_eps1, eta, approx_err, obs_norm)
    # Call the original output function
    result = output(eta, ref_eps1, ref_eps2, obs_norm, num_trials)
    # Prepend approx_err, ref_eps1, ref_eps2 to the result tuple
    return (approx_err, ref_eps1, ref_eps2) + result

def generate_ref_results(
    approx_errls,
    ref_eps1_ls,
    eta,
    obs_norm,
    num_trials
):
    """
    For each approx_err in approx_errls and each ref_eps1 in ref_eps1_ls,
    computes ref_eps2 = compute_eps2(ref_eps1, eta, approx_err, obs_norm),
    runs output() in parallel using ProcessPoolExecutor,
    collects all results into a pandas DataFrame
    """
    # Prepare parameter combinations
    params_list = [
        (approx_err, ref_eps1, eta, obs_norm, num_trials)
        for approx_err in approx_errls
        for ref_eps1 in ref_eps1_ls
    ]

    # Execute tasks in parallel
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(_run_task, params_list))

    # Define DataFrame columns
    columns = [
        "approx_err",
        "ref_eps1",
        "ref_eps2",
        "true_eps1",
        "true_eps2",
        "M",
        "approx_err_out",
        "meas_overhead",
        "expected_copies",
        "product_cost",
        "sample_mean",
        "sample_std",
        "25percentile",
        "50percentile",
        "95percentile",
        "coeff_ls"
    ]

    # Create DataFrame
    df = pd.DataFrame(results, columns=columns)
    return df



if __name__ == "__main__":

    # parameter definitions
    eta          = 0.40
    obs_norm     = 1.0
    num_trials   = 10**7
    approx_errls = [0.1, 0.01, 0.001, 0.0001, 1e-5, 1e-6, 1e-7, 1e-8]
    ref_eps1_ls  = np.linspace(0.05,0.15,15)

    df = generate_ref_results(
        approx_errls,
        ref_eps1_ls,
        eta,
        obs_norm,
        num_trials
    )

    output_path = (
        Path(__file__).resolve().parents[1]
        / "result"
        / "results_hybrid_eta40_new.csv"
    )
    df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

    
