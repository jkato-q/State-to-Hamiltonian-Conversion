# Hardware demonstration and noiseless simulations

Code and data for the hardware demonstration and noiseless simulations associated with:

> K. Wada, J. Kato, H. Harada, and N. Yamamoto,  
> *State-to-Hamiltonian conversion with a few copies*,  
> arXiv:2509.14791 (2025).  
> https://arxiv.org/abs/2509.14791

Repository maintainer: [jkato-q](https://github.com/jkato-q).

## Repository contents

| Path | Contents |
| --- | --- |
| [source/](source/) | Circuit generation, hardware and simulator execution, aggregation, and error-mitigation code |
| [source/README.md](source/README.md) | Instructions for using the code |
| [source/generation_parameters.json](source/generation_parameters.json) | Circuit-generation parameters |
| [source/execution_parameters.json](source/execution_parameters.json) | Backend selection, repetitions, and IBM Runtime options |
| [data/hardware/](data/hardware/) | Hardware job inputs, saved Runtime results, and experimental metadata |
| [data/noiseless/](data/noiseless/) | Simulator input circuits and aggregation inputs |
| [results/hardware/summary_results.csv](results/hardware/summary_results.csv) | Hardware probability estimates from ten repeated runs |
| [results/noiseless/summary_results.csv](results/noiseless/summary_results.csv) | Noiseless probability estimates from ten repeated runs |

## Experiments

The data contain three algorithm labels.

| `algorithm` | Method | Hardware mitigation used in the paper's main comparison |
| --- | --- | --- |
| `virtual` | Virtual state-to-Hamiltonian conversion | `exp` |
| `copy_matched` | Conventional method with the copy count matched to the virtual method | `exp` |
| `accuracy_targeted` | Conventional method with `target_accuracy=0.1` | `lin` |

Each algorithm is evaluated at

$$
t/\pi = 0.1, 0.2, \ldots, 1.0,
$$

with ten repeated runs at each time point.

## Data files

### Hardware

Each hardware job has its own directory under `data/hardware/`.

| File | Contents |
| --- | --- |
| `pubs.pkl` | Submitted Estimator inputs, including circuits, observables, and requested precision |
| `intermediates.pkl` | Time points, virtual-component weights, normalization factors, and grouping information for aggregation |
| `runtime_result.json` | Saved IBM Runtime result |
| `record.json` | Job ID, date, and recorded software versions |
| `results.csv` | Per-job processed results |
| `gate_profile.csv` | Gate counts and associated calibration information |
| `qubit_profile.csv` | Qubit calibration information |

The Runtime result JSON files can be loaded with `RuntimeDecoder` from `qiskit_ibm_runtime`. See [source/README.md](source/README.md) for an example.

### Noiseless simulation

Simulator inputs are stored in:

- [data/noiseless/virtual_copy_matched/](data/noiseless/virtual_copy_matched/)
- [data/noiseless/accuracy_targeted/](data/noiseless/accuracy_targeted/)

Each directory contains `pubs.pkl` and `intermediates.pkl`.


## Summary CSV format

| Column | Meaning |
| --- | --- |
| `algorithm` | `virtual`, `copy_matched`, or `accuracy_targeted` |
| `mitigation` | Processing method, defined below |
| `time` | Evolution time $t$ in **radians** |
| `0`–`9` | Probability estimates from ten repeated runs |

Each per-run probability estimate is computed as

$$
\hat{p} = \hat{x}^{\,2} + \hat{y}^{\,2},
$$

where $\hat{x}$ and $\hat{y}$ are the reconstructed X and Y components after the indicated processing. For the virtual method, the components are combined using the saved weights and normalization factors.

### Mitigation labels

For the hardware results:

| `mitigation` | Meaning |
| --- | --- |
| `raw` | Estimates at noise factor 1, before zero-noise extrapolation |
| `ibm` | Estimates computed from the expectation values returned in the IBM Runtime result's `data.evs` fields |
| `lin` | Local linear zero-noise extrapolation of the reconstructed X and Y components |
| `exp` | Local exponential zero-noise extrapolation of the reconstructed X and Y components |

Hardware `raw` values retain the measurement mitigation and twirling used by the Runtime job. The label does not mean that all error mitigation was disabled.

For `lin` and `exp`, X and Y are extrapolated separately before forming the probability estimate. The implementation is in [source/em_processing.py](source/em_processing.py).

The noiseless summary uses only `raw`, meaning simulator output without a device noise model or error mitigation. Finite sampling fluctuations remain.

## Using the source code

Run the examples from the `simulation/` directory (`cd simulation` from the repository root).

See [source/README.md](source/README.md) for instructions on:

- Generating circuits for the three methods.
- Executing PUBs on IBM hardware or a noiseless simulator.
- Loading saved Runtime results.
- Aggregating expectation values and applying zero-noise extrapolation.

The generation JSON contains a list of argument dictionaries for each circuit type. Each dictionary corresponds to one time batch and can be passed directly to the corresponding generator, with `backend` supplied separately. Angles and times are stored in radians.

The execution JSON specifies the backend name, the number of repetitions, and the hardware Runtime options. Repetitions reuse the same generated PUBs.

## License

This repository is distributed under the [MIT License](../LICENSE).
