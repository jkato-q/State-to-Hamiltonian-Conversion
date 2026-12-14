# Quantum PCA calculations

Code and numerical results for the quantum PCA application.

## Contents

| Path | Contents |
| --- | --- |
| [source/coherent_filter.py](source/coherent_filter.py) | Coherent-filter calculations and copy-number statistics |
| [source/hybrid_filter.py](source/hybrid_filter.py) | Hybrid-filter calculations and sampled copy-number statistics |
| [source/find_opt_filter.py](source/find_opt_filter.py) | Filter-coefficient optimization |
| [source/sampling_num_copies.py](source/sampling_num_copies.py) | Copy-number distributions and sampling routines |
| [source/quantumPCA.py](source/quantumPCA.py) | Conventional quantum PCA comparison |
| [source/graph_DME.ipynb](source/graph_DME.ipynb) | DME copy-number and distribution plots |
| [result/](result/) | Archived coherent and hybrid CSV results for eta = 0.20, 0.30, and 0.40 |

## Run the calculations

The Python code uses NumPy, SciPy, pandas, and Matplotlib. Jupyter is also
needed to open the notebook.

From the repository root:

```bash
python pca/source/coherent_filter.py
python pca/source/hybrid_filter.py
```

Calculation settings are in each script's `if __name__ == "__main__":` block.
Both scripts currently use `eta = 0.40` and save their CSV output in
`pca/result/`, using the corresponding `results_*_eta40_new.csv` filename.
For another eta value, update both `eta` and the output filename before
running. To keep the archived CSV unchanged, choose a new output filename.

The hybrid script currently uses `num_trials = 10**7` for each parameter
combination, so a full run can require substantial time and memory.
Its sampling uses no fixed random seed; repeated runs can give different
sample statistics.

To open the plotting notebook, start Jupyter from its source directory:

```bash
cd pca/source
jupyter notebook graph_DME.ipynb
```

The notebook uses the neighboring `sampling_num_copies.py` module and
calculates its plot data directly.
