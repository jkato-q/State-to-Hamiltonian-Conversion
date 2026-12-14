import numpy as np
from scipy.signal import remez
import matplotlib.pyplot as plt
import sys

def find_min_M(eta, eps1, eps2, M_max, normalize=False, grid_points_err=10**3):
    """
    Find the filter function F(w) = \sum_{k=0}^M coeff_ls[k] cos(kw) s.t.

    |F(x)-1| < pass band error (< eps1) for all x in [0,eta]
    |F(x)|   < stop band error (< eps2) for all x in [1-eta,1]
    
    via remez algorithm
    If normalize is True, the filter is normalized in the sense of 

    |F(2arccos(x))| < 1 for all x in [-1,1]
    
    Returns
    -------
    Filter order M : int
    Filter coefficients : ndarray
    pass band error : float
    stop band error : float

    """

    bands   = [0, eta/np.pi, (1-eta)/np.pi, 1]
    desired = [1, 0]
    weight  = [1/eps1, 1/eps2]

    for M in range(1, M_max+1):
        numtaps = 2*M + 1
        h = remez(numtaps, bands, desired, weight=weight, fs=2, maxiter=100, grid_density=512)

        x1 = np.linspace(0,     eta, grid_points_err, endpoint=True)
        x2 = np.linspace(1-eta,   1, grid_points_err, endpoint=True)

        k = np.arange(1, M+1)

        if normalize:
            h_tail = h[M+1:]
            x_all = np.linspace(-1, 1, 10*grid_points_err, endpoint=True)
            y_all = 2*np.arccos(x_all)
            norm  = np.max( h[M] + 2 * h_tail @ np.cos(np.outer(k, y_all)) )

            if norm > 1:
                h = h/norm

        h_tail = h[M+1:]
        F1 = h[M] + 2 * h_tail @ np.cos(np.outer(k, x1))
        F2 = h[M] + 2 * h_tail @ np.cos(np.outer(k, x2))

        err1 = np.max(np.abs(F1 - 1) / eps1)
        err2 = np.max(np.abs(F2 - 0) / eps2)
        sM = max(err1, err2)

        if sM < 1 - 1e-8:
            coeff_ls = []
            coeff_ls.append(h[M])
            for val in h_tail:
                coeff_ls.append(2*val)
            return M, np.array(coeff_ls), eps1*err1, eps2*err2

    print("please set larger M_max")
    sys.exit()
    return None, None, None


if __name__ == '__main__':

    # parameters
    eta   = 0.3
    eps1  = 0.1
    eps2  = 0.01
    M_max = 100
    normalize = True

    # run 
    M, coeff_ls, true_eps1, true_eps2 = find_min_M(eta, eps1, eps2, M_max, normalize)
    print(f"Filter order M = {M}")
    print(f"PASS band error = {true_eps1}")
    print(f"STOP band error = {true_eps2}")
    print(f"Filter coeffs = {coeff_ls}")

    # graph
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    x_ls = np.linspace(-np.pi, np.pi, 20000)
    k = np.arange(1,M+1)
    y_ls = coeff_ls[0] + coeff_ls[1:] @ np.cos(np.outer(k,x_ls))
    ax = axes[0]
    ax.plot(x_ls, np.abs(y_ls), label="Filter function F(x)")
    # ax.plot(x_ls, (y_ls), label="Filter function F(x)")
    ax.legend()
    ax.set_yscale("log")
    
    ax.axvline(1, 0, 10, linestyle="dotted", color="gray", linewidth=1)
    ax.axvline(1-eta, 0, 10, linestyle="dotted", color="gray", linewidth=1)
    ax.axvline(-1, 0, 10, linestyle="dotted", color="gray", linewidth=1)
    ax.axvline(-1+eta, 0, 10, linestyle="dotted", color="gray", linewidth=1)
    ax.axvline(eta, 0, 10, linestyle="dotted", color="gray", linewidth=1)
    ax.axvline(-eta, 0, 10, linestyle="dotted", color="gray", linewidth=1)
    ax.axhline(1, -2*np.pi, 2*np.pi, linestyle="dotted", color="gray", linewidth=1)
    ax.axhline(1-true_eps1, -2*np.pi, 2*np.pi, linestyle="dotted", color="#EA0AAA", linewidth=1)
    ax.axhline(1+true_eps1, -2*np.pi, 2*np.pi, linestyle="dotted", color="#EA0AAA", linewidth=1)
    ax.axhline(true_eps2, -2*np.pi, 2*np.pi, linestyle="dotted", color="#EA0AAA", linewidth=1)
    
    ax = axes[1]
    x_ls = np.linspace(-1, 1, 20000)
    k = np.arange(1,M+1)
    y_ls = coeff_ls[0] + coeff_ls[1:] @ np.cos(np.outer(k,2*np.arccos(x_ls)))
    ax.plot(x_ls, y_ls, label="F(2arccos(x))")
    ax.legend()
    ax.axhline(1, -2*np.pi, 2*np.pi, linestyle="dotted", color="gray", linewidth=1)
    ax.axhline(1-true_eps1, -2*np.pi, 2*np.pi, linestyle="dotted", color="#EA0AAA", linewidth=1)
    ax.axhline(1+true_eps1, -2*np.pi, 2*np.pi, linestyle="dotted", color="#EA0AAA", linewidth=1)

    plt.tight_layout()
    plt.show()