import math
import random
import numpy as np
import matplotlib.pyplot as plt

def FFT_signal2prob(signal, p):
    """
    len(signal) = 2^p
    """
    FFT_signal = np.fft.fft(signal)
    prob = abs(FFT_signal / (2**p))**2
    return prob

def prob_PE(m, targ_phi):
    """
    2**m =: M, targ_phi in [0,2*pi), l in {0,1,...,2^m-1}
    """
    signal = [np.exp((1j) * k * targ_phi) for k in range(2**m)]
    prob_ls = FFT_signal2prob(signal, m)
    # print("DEBUG:", np.sum(prob_ls))
    # return prob_ls[l]
    return prob_ls


def prob_PE_sin(m: int, targ_phi: float) -> np.ndarray:
    """
    Compute the probability vector via a sine-windowed FFT with phase offset.
    """
    # 1. FFT length
    M = 1 << m  # 2**m
    k = np.arange(M)

    # 2. Sine window coefficients a_k = sqrt(2/M) * sin(pi*(k+1/2)/M)
    a = np.sqrt(2.0 / M) * np.sin(np.pi * (k + 0.5) / M)

    # 3. Apply phase offset exp(i k targ_phi)
    a_phased = a * np.exp(1j * k * targ_phi)
    # print("DEBUG:", a)
    # print("DEBUG:", np.exp(1j * k * targ_phi))
    # print("DEBUG:", a_phased)

    # 4. Compute FFT and scale by 1/√M
    fft_signal = np.fft.fft(a_phased) / np.sqrt(M)

    # 5. Form probability vector
    prob_vec = np.abs(fft_signal) ** 2
    # print("DEBUG:", np.sum(prob_vec))

    return prob_vec

def approx_err_qPCA(m, lam, obs_norm):

    M = 2**m
    l_star = min(round((1 - lam) * M), M - 1)
    # print(l_star)

    P0 = prob_PE(m=m, targ_phi=(1-lam)*2*np.pi)[l_star]
    P1 = prob_PE(m=m, targ_phi=lam*2*np.pi)[l_star]

    # print("Hadamard")
    # print(P0)
    # print(P1)
    # print()

    approx_err = 2*obs_norm*lam*P1 / ( (1-lam)*P0+lam*P1 )

    proj_prob = (1-lam)*P0+lam*P1

    return approx_err, proj_prob

def approx_err_improved_qPCA(m, lam, obs_norm):

    M = 2**m
    l_star = min(round((1 - lam) * M), M - 1)
    # print(l_star)

    P0 = prob_PE_sin(m=m, targ_phi=(1-lam)*2*np.pi)[l_star]
    P1 = prob_PE_sin(m=m, targ_phi=lam*2*np.pi)[l_star]

    # print("Sin")
    # print(P0)
    # print(P1)
    # print()

    approx_err = 2*obs_norm*lam*P1 / ( (1-lam)*P0+lam*P1 )

    proj_prob = (1-lam)*P0+lam*P1

    return approx_err, proj_prob

def qPCA_had(m_max, lam, obs_norm):

    approx_err_ls = []
    m_overhead_ls = []
    num_copy_ls   = []

    for m in range(0,m_max):
        m = 2*m+1
        res = approx_err_qPCA(m, lam, obs_norm)
        approx_err_ls.append(res[0])
        m_overhead_ls.append(1/res[1])
        copies = 4 * (np.pi**2) * ((2**m-1)**2) / (res[0]*(1-lam))
        num_copy_ls.append(copies)
    
    return approx_err_ls, m_overhead_ls, num_copy_ls

def qPCA_sin(m_max, lam, obs_norm):

    approx_err_ls = []
    m_overhead_ls = []
    num_copy_ls   = []

    for m in range(0,m_max):
        m = 2*m+1
        res = approx_err_improved_qPCA(m, lam, obs_norm)
        approx_err_ls.append(res[0])
        m_overhead_ls.append(1/res[1])
        copies = 4 * (np.pi**2) * ((2**m-1)**2) / (res[0]*(1-lam))
        num_copy_ls.append(copies)
    
    return approx_err_ls, m_overhead_ls, num_copy_ls

if __name__ == '__main__':

    lam = 0.4
    obs_norm = 1.0
    m_max = 6

    fig, axes = plt.subplots(1,2)
    ax = axes[0]

    res_had = qPCA_had(m_max, lam, obs_norm)
    res_sin = qPCA_sin(m_max, lam, obs_norm)

    ax.plot(np.log10(np.array(res_had[0])), res_had[2], label="Had")
    ax.plot(np.log10(np.array(res_sin[0])), res_sin[2], label="Sin")

    ax.set_xlim(0,-10)
    ax.set_yscale("log")
    ax.legend()

    ax = axes[1]

    ax.plot(np.log10(np.array(res_had[0])), res_had[1], label="Had")
    ax.plot(np.log10(np.array(res_sin[0])), res_sin[1], label="Sin")

    ax.set_xlim(0,-10)
    ax.set_ylim(1,30)
    ax.legend()

    plt.show()
