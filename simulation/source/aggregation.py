"""Original summary_results from ibm_exec_v4.ipynb (commit d9b95a7).

The function below is copied verbatim, including its arguments and DataFrame
return value. It can aggregate hardware or simulator Estimator results.
The supplied res[i].data.evs may already include Runtime error mitigation.
"""

import numpy as np
import pandas as pd


def summary_results(intermediates, res, need_conventional):
    t = [intermediates[i][0] for i in range(len(intermediates))]
    dict_vr = {i_t: 0 for i_t in range(len(intermediates))}
    dict_vi = {i_t: 0 for i_t in range(len(intermediates))}
    if need_conventional:
        dict_cr = {i_t: 0 for i_t in range(len(intermediates))}
        dict_ci = {i_t: 0 for i_t in range(len(intermediates))}
    offset = 0
    for i, itm in enumerate(intermediates):
        num_circ_for_virtual = len(itm[4]) # for X measurement
        for i_circ in range(num_circ_for_virtual):
            dict_vr[i] += res[offset + 2 * i_circ].data.evs * itm[4][i_circ] * itm[3]
            dict_vi[i] += res[offset + 2  * i_circ + 1].data.evs * itm[4][i_circ] * itm[3]

        if need_conventional:
            dict_cr[i] = res[offset + 2*num_circ_for_virtual].data.evs
            dict_ci[i] = res[offset + 2*num_circ_for_virtual + 1].data.evs
        offset += 2 * num_circ_for_virtual + 2 * int(need_conventional)

    df = pd.DataFrame({
        'vr': dict_vr,
        'vi': dict_vi,
        'cr': dict_cr,
        'ci': dict_ci}) if need_conventional else pd.DataFrame({'vr': dict_vr,'vi': dict_vi})

    df.index = t
    df = df.astype('float64')
    df['vprob'] = df['vr'] **2 + df['vi'] **2
    df['vabs'] = np.sqrt(df['vprob'])
    
    if need_conventional:
        df['cprob'] = df['cr'] **2 + df['ci'] **2
        df['cabs'] = np.sqrt(df['cprob'])
    return df
