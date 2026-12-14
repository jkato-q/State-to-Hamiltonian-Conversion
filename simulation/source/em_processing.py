"""EM processing for the VDME hardware demonstration.

Source: jkato-q/vdme, commit d9b95a7, result_analysis.ipynb.
Paper fits: exponential for virtual and conventional (copy matched),
linear for conventional (accuracy targeted).
"""

import numpy as np
from scipy.optimize import curve_fit


def fit_zne(noise_factors, values, stds, method="exponential"):
    """Fit one expectation value and return its value at zero noise."""
    noise_factors = np.asarray(noise_factors, dtype=float)
    values = np.asarray(values, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if values.shape != noise_factors.shape or stds.shape != values.shape:
        raise ValueError("Noise factors, values and standard errors must have the same shape.")
    if np.any(stds <= 0):
        raise ValueError("Standard errors for the fit must be positive.")

    if method == "linear":
        model = lambda x, a, b: a + b * x
        bounds = ([-1, -np.inf], [1, np.inf])
    elif method == "exponential":
        model = lambda x, a, b: a * np.exp(-b * x)
        bounds = ([-1, 0], [1, np.inf])
    else:
        raise ValueError("Choose 'linear' or 'exponential'.")

    # Same fit bounds, weighting and default options as the notebook.
    parameters, _ = curve_fit(model, noise_factors, values, sigma=stds, bounds=bounds)
    return float(parameters[0])


def mitigate_result(result, intermediates, virtual_method="exponential",
                    conventional_method="exponential", noise_factors=None):
    """Return X, Y and probability for each time, without averaging runs.

    result is the IBM result restored with RuntimeDecoder, not a JSON dict.
    Each intermediate is (t, pubs_virtual, pubs_conventional, c_oh, weights).
    For each time, result contains the virtual X/Y pairs first, followed by
    the conventional X/Y pair. Preserve this PUB order when loading data.

    Use conventional_method="linear" for accuracy-targeted experiments.
    The default exponential fits reproduce the virtual/copy-matched runs.
    If noise_factors is omitted, read it from result.metadata.

    Return a list of dictionaries with time and, when that series exists,
    vr, vi, vprob (virtual) or cr, ci, cprob (conventional).
    vr/cr and vi/ci are the extrapolated real and imaginary components;
    vprob/cprob is their squared magnitude. time is the saved t, not t/pi.
    """
    if noise_factors is None:
        noise_factors = result.metadata["resilience"]["zne"]["noise_factors"]
    noise_factors = np.asarray(noise_factors, dtype=float)

    expected_pubs = sum(len(item[1]) + len(item[2]) for item in intermediates)
    if len(result) != expected_pubs:
        raise ValueError("The result and intermediates contain different numbers of PUBs.")

    rows = []
    offset = 0
    for t, pubs_virtual, pubs_conventional, c_oh, weights in intermediates:
        n_virtual = len(pubs_virtual)
        n_conventional = len(pubs_conventional)
        if n_virtual != 2 * len(weights) or n_conventional not in (0, 2):
            raise ValueError("Each component must have an X/Y PUB pair.")
        row = {"time": float(t)}

        if n_virtual:
            # 1. Combine the virtual terms at each noise factor.
            real_noise = np.zeros(len(noise_factors))
            imag_noise = np.zeros(len(noise_factors))
            real_variance = np.zeros(len(noise_factors))
            imag_variance = np.zeros(len(noise_factors))

            for i, weight in enumerate(weights):
                real_data = result[offset + 2 * i].data
                imag_data = result[offset + 2 * i + 1].data
                real_noise += real_data.evs_noise_factors * weight * c_oh
                imag_noise += imag_data.evs_noise_factors * weight * c_oh
                real_variance += (real_data.stds_noise_factors * weight * c_oh) ** 2
                imag_variance += (imag_data.stds_noise_factors * weight * c_oh) ** 2

            # 2. Extrapolate X and Y separately, then form X(0)^2 + Y(0)^2.
            real = fit_zne(noise_factors, real_noise, np.sqrt(real_variance), virtual_method)
            imag = fit_zne(noise_factors, imag_noise, np.sqrt(imag_variance), virtual_method)
            row.update(vr=real, vi=imag, vprob=real**2 + imag**2)

        if n_conventional:
            # 3. The conventional X/Y pair follows all virtual terms.
            real_data = result[offset + n_virtual].data
            imag_data = result[offset + n_virtual + 1].data
            real = fit_zne(noise_factors, real_data.evs_noise_factors,
                           real_data.stds_noise_factors, conventional_method)
            imag = fit_zne(noise_factors, imag_data.evs_noise_factors,
                           imag_data.stds_noise_factors, conventional_method)
            row.update(cr=real, ci=imag, cprob=real**2 + imag**2)

        rows.append(row)
        offset += n_virtual + n_conventional

    return rows
