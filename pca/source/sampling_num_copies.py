import numpy as np
from scipy.special import lambertw, gammaln
import matplotlib.pyplot as plt
import math
import sys
import random

# def compute_L(eps):
#     """
#     Return integer L => 0.5*ln(1/eps)/W_0((1/e)ln(1/eps)) - 0.5
#     """
#     x = np.log(1/eps)
#     w = lambertw(x/np.e, k=0).real
#     Q = x / w
    
#     res = int(np.ceil(0.5 * Q - 0.5))
    
#     ### check (2L+1)! => 1/eps
#     if x <= gammaln(2*res+2):
#         pass
#     else:
#         print("wrong L")
#         sys.exit()

#     return res

def compute_L_from_q(q):
    """Return the truncation order from Eq. (79) for q = 3*T**2/(r*eps)."""
    if not math.isfinite(q) or q < 0:
        raise ValueError("q must be finite and nonnegative")
    if q <= 1:
        return 0

    log_q = math.log(q)
    n = 1  # n = 2*L + 1
    while n * math.log(n) - n + 1 < log_q:
        n += 2
    return (n - 1) // 2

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

def compute_moments(x, L):
    """
    Return E[l], Var[l], sum p_l(x) (r.v. l ~ p_l(x))
    """
    
    C, p = compute_C_and_p(x, L)
    
    mean_val = 0
    e2_val   = 0
    tot_prob = 0
    for l in range(len(p)):
        mean_val += l*p[l]
        e2_val   += (l**2)*p[l]
        tot_prob += p[l]
        
    var_val = e2_val - mean_val**2

    return mean_val, var_val, tot_prob

def preprocessing(coeff_ls, bias, obs_norm = 1.0):
    """
    coeff_ls[k] = f(k) (k=0,1,...,N), bias > 0, obs_norm > 0 (default 1.0)
    
    Return ([0,E_1,E_2,...], [0,L_1,L_2,...], upper bound value of Var[mu], expected num of copies)
    """
    
    ### Compute E_k, L_k
    N = len(coeff_ls)-1
    nonconstant_norm = sum(abs(fk) for fk in coeff_ls[1:])
    q = 3 * obs_norm * nonconstant_norm / (4 * bias)
    L = compute_L_from_q(q)
    Lk_ls = [0] + [L]*N
    Ek_ls = [0] + [compute_moments(x=1/(2*k), L=L)[0] for k in range(1, N+1)]
    
    sigma_ls = [obs_norm]+([np.sqrt(np.e)*obs_norm]*N)
    ls_1 = [
        abs(coeff_ls[k])*sigma_ls[k]/np.sqrt(1+2*(k**2)+4*(k**2)*Ek_ls[k])
        for k in range(N+1)
    ]
    
    ls_2 = [
        abs(coeff_ls[k])*sigma_ls[k]*np.sqrt(1+2*(k**2)+4*(k**2)*Ek_ls[k])
        for k in range(N+1)
    ]
    
    upVar = sum(ls_1) * sum(ls_2)
    expected_copies = (sum(ls_1)**(-1)) * sum(ls_2)
    
    return Ek_ls, Lk_ls, upVar, expected_copies

def statistics_mu(n_samples, coeff_ls, Ek_ls, Lk_ls, obs_norm=1.0):
    """
    Return mean and squared root of unbiased sample variance for the number of copies
    """
    N = len(coeff_ls) - 1
    ks = np.arange(N+1)

    sigma_ls = np.array([obs_norm] + [math.sqrt(math.e)*obs_norm]*N)
    Ek_arr   = np.array(Ek_ls)
    denom    = np.sqrt(1 + 2*ks**2 + 4*ks**2 * Ek_arr)
    w   = np.abs(coeff_ls) * sigma_ls / denom
    lam = w / np.sum(w)

    sampled_ks = np.random.choice(ks, size=n_samples, p=lam)
    # print(sampled_ks)

    mus = np.empty(n_samples, dtype=float)

    mask0 = (sampled_ks == 0)
    mus[mask0] = 1.0
    
    unique_ks, counts = np.unique(sampled_ks[~mask0], return_counts=True)

    for k, m in zip(unique_ks.astype(int), counts):
        x = 1.0 / (2 * k)
        Ck, pk = compute_C_and_p(x=x, L=Lk_ls[k])
        draws = np.random.choice(len(pk), size=(m, 2*k*k), p=pk)
        # print(draws)
        sum_l = draws.sum(axis=1)
        idxs = np.where(sampled_ks == k)[0]
        mus[idxs] = 1 + 2*k*k + 2*sum_l

    # print(np.sum([lam[idx]*(1+2*idx*idx+4*idx*idx*Ek_ls[idx]) for idx in range(len(lam))]))
    # print(mus.mean())

    return mus.mean(), mus.std(ddof=1), unique_ks, counts, mus
    # return mus



if __name__ == "__main__":
    
    ### probability distribution for the proposed DME
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))

    ax = axes[0][0]
    q_ls = [0.8**(-i) for i in range(70)]
    ax.plot(q_ls, [compute_L_from_q(q) for q in q_ls])
    ax.set_xscale("log")
    ax.set_xlabel(r"$q=3T^2/(r\varepsilon)$")
    ax.set_ylabel("L")
    ax.grid(True)

    L_list = [L for L in range(15)]
    x_list = [1, 1/2, 1/4, 1/8, 1/16]

    for x in x_list:
        moments = [compute_moments(x, L) for L in L_list]
        axes[0][1].plot(L_list, [m[0] for m in moments], label=f"T/r={x}")
        axes[1][0].plot(L_list, [np.sqrt(m[1]) for m in moments], label=f"T/r={x}")
        axes[1][1].plot(L_list, [m[2] for m in moments], label=f"T/r={x}")

    ax = axes[0][1]
    ax.set_ylabel(r"Mean $E[l]$")
    ax.set_xlabel("L")
    ax.legend()

    ax = axes[1][0]
    ax.set_ylabel(r"Standard deviation $\sqrt{Var[l]}$")
    ax.set_xlabel("L")
    ax.legend()

    ax = axes[1][1]
    ax.set_ylabel("[Debug] normalization")
    ax.set_xlabel("L")
    ax.legend()

    plt.tight_layout()
    plt.show()