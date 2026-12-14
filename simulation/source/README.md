# Circuit generation, execution, and analysis

## Parameter files

| File | Inputs |
| --- | --- |
| [`generation_parameters.json`](generation_parameters.json) | State-preparation angle, time batches, reference shots, accuracy target, and circuit-generation settings |
| [`execution_parameters.json`](execution_parameters.json) | Backend name, repetitions, and hardware Runtime options |

The generation file has three independent profiles. Each profile is a list
of argument dictionaries, one per time batch. Each dictionary is passed
directly to its generator with `**parameters`, with `backend` supplied
separately.

| Profile | Generator | Time batches / pi |
| --- | --- | --- |
| `virtual_copy_matched` | `generate_virtual_pubs` | One batch: 0.1, 0.2, ..., 1.0 |
| `accuracy_targeted_hardware` | `generate_accuracy_targeted_pubs` | Three batches: 0.1-0.6; 0.7-0.9; 1.0 |
| `accuracy_targeted_noiseless` | `generate_accuracy_targeted_pubs` | One batch: 0.1, 0.2, ..., 1.0; measurement/reset enabled |

`prep_angle` and `times` use radians, matching the generator arguments.
For example, `prep_angle=1.5707963267948966` means pi/2. Each dictionary's
`times` is a one-dimensional list for one time batch. That batch produces
one set of PUBs, which is reused for all repetitions.

In the execution file, `options` contains the arguments used to construct
`EstimatorOptions` and pass it as `options` to `run_hardware`.
`backend_name` selects the backend object; `repetitions` controls the outer
execution loop. These two fields are execution controls, not keyword
arguments passed directly to `run_hardware` or `run_noiseless`.
`shots` belongs to generation; `repetitions` belongs to execution.

These files provide concrete inputs for new runs. `seed=1`,
`layout_trials=20`, and the default CZ target are proposed regeneration
choices where the original values are unknown. They are not a reconstruction
of every historical generation setting. In these input files,
`target_cz_counts: null` means Python `None`: the current generator uses
its default early-stop target of one CZ per time point.

## Settings for the published experiments

The following table identifies the archived data. Historical settings were
checked against the
[experimental log](https://github.com/jkato-q/vdme/blob/30f7fc1b66b5eb165b116802af58d6449e86250f/experimental_log.md),
the [execution notebook](https://github.com/jkato-q/vdme/blob/30f7fc1b66b5eb165b116802af58d6449e86250f/ibm_exec_v4.ipynb),
saved PUBs, and returned Runtime metadata.

| Execution | Algorithms | Time / pi | Repetitions | Saved inputs |
| --- | --- | --- | --- | --- |
| Hardware, 2026-07-30 | `virtual`, `copy_matched` | 0.1, 0.2, ..., 1.0 | 10 | Jobs in [`data/hardware/jobs.csv`](../data/hardware/jobs.csv) |
| Hardware, 2026-08-12 | `accuracy_targeted` | 0.1, 0.2, ..., 0.6 | 10 | Jobs in the same index |
| Hardware, 2026-08-13 | `accuracy_targeted` | 0.7, 0.8, 0.9 | 10 | Jobs in the same index |
| Hardware, 2026-08-18 | `accuracy_targeted` | 1.0 | 10 | Jobs in the same index |
| Noiseless | `virtual`, `copy_matched` | 0.1, 0.2, ..., 1.0 | 10 | [`data/noiseless/virtual_copy_matched`](../data/noiseless/virtual_copy_matched) |
| Noiseless | `accuracy_targeted` | 0.1, 0.2, ..., 1.0 | 10 | [`data/noiseless/accuracy_targeted`](../data/noiseless/accuracy_targeted) |

- The generation reference was `shots=10000`, with `prep_angle=pi/2`
  and `target_accuracy=0.1` for accuracy targeted. Virtual components have
  different precision allocations. The actual hardware shot counts are
  recorded per PUB in `runtime_result.json`.
- The logged hardware settings for July 30 and August 12 used
  `search_layout=True` and `prepare_data_first=False`. The August 12 log
  records `seed=1`; the virtual generation seed is unconfirmed. Historical
  layout-search trial counts and CZ targets are unconfirmed. The long-time
  hardware groups do not separately record their layout-search, preparation
  order, or seed settings.
- All 40 hardware results record measurement mitigation, ZNE with noise
  factors 1, 3, and 5, gate/measurement twirling, and disabled DD and PEC.
  The Runtime extrapolator candidates are exponential and linear; the local
  fit used for the paper is specified in the analysis section below.
  Each job's `record.json` stores Python 3.14.0, Qiskit 2.5.1, and
  qiskit-ibm-runtime 0.47.0.
- Hardware runs use separate copies without measurement/reset reuse.
  The available accuracy-targeted noiseless inputs use measurement and
  reset to reuse the data qubit. Virtual/copy-matched noiseless inputs
  are identical to the inputs of hardware job `d9lhsooii2cc73ehhdj0`.
- Noiseless data retain ten per-run probabilities per algorithm and time.
  The original per-PUB results and sampling seeds are unavailable, so the
  exact historical samples cannot be regenerated from this record alone.
  The accuracy-targeted input file's identity with the original inputs
  used for those samples has not been independently established.

## Use the source modules

Run the examples in this README from the `simulation/` directory.
From the repository root:

```bash
cd simulation
```

Keep this working directory when starting Python. All relative file paths
below are relative to `simulation/`. For example:

```python
from source.circuit_generation import (
    generate_virtual_pubs,
    generate_accuracy_targeted_pubs,
)
from source.execution import run_hardware, run_noiseless
from source.experiment_io import save_hardware_inputs
from source.aggregation import summary_results
from source.em_processing import fit_zne, mitigate_result
```

## Files

| File | Role | Public entry points |
| --- | --- | --- |
| `cswap.py` | Controlled partial-SWAP and LCS circuits | `CPartialSwapV3`, `CSwapLCSV3` |
| `circuit_generation.py` | State preparation, circuit construction, shot allocation, and transpilation | `generate_virtual_pubs`, `generate_accuracy_targeted_pubs` |
| `execution.py` | Run the prepared PUBs | `run_hardware`, `run_noiseless` |
| `experiment_io.py` | Save hardware inputs and calibration metadata | `save_hardware_inputs` |
| `aggregation.py` | Aggregate returned expectation values into per-run probabilities | `summary_results` |
| `em_processing.py` | Apply linear or exponential zero-noise extrapolation | `fit_zne`, `mitigate_result` |

Both generators take a Qiskit `backend` object. Choose the backend before
calling them; layout search and transpilation use that same object.
The generation module does not obtain an IBM backend internally.

## Select a backend for a new run

Read the two parameter files from the `simulation/` directory. Configure your IBM
account locally, then select the backend named in the execution file.
`ibm_kawasaki` is the historical backend choice; use an available compatible
backend if you need a different target for a new run.

```python
import json
from pathlib import Path

from qiskit_ibm_runtime import QiskitRuntimeService

with Path("source/generation_parameters.json").open() as file:
    generation_settings = json.load(file)
with Path("source/execution_parameters.json").open() as file:
    execution_settings = json.load(file)

backend = QiskitRuntimeService().backend(execution_settings["backend_name"])
```

Account configuration and API tokens are kept outside this repository.
Saved-result analysis in the section below does not require an IBM connection.

## Generate PUBs

`generate_virtual_pubs` uses `ceil(time**2)` copies at each time.
Set `include_copy_matched=True` to include the conventional comparison
with the same copy count.
With `search_layout=True`, the selected initial layout is reused for
all PUBs at the same time point.

`target_cz_counts` contains one CZ-count target per time point.
The profiles with layout search explicitly select the generation seed and
the number of layout trials. The selected layout-search seed is also used for virtual
shot allocation. If you supply custom CZ targets, their count must match
the time points in the batch being generated.

`generate_accuracy_targeted_pubs` uses
`ceil(time**2 / target_accuracy)` copies. The default is
`target_accuracy=sqrt(1 / shots)`; specify `target_accuracy=0.1` for
the accuracy target used in the paper. Set `use_measurement_reset=True`
to reuse one data qubit with mid-circuit measurement and reset.
This option bypasses initial-layout search and prepares the reused data
qubit at each step. Its JSON profile omits the unused layout-search and
`prepare_data_first` settings.

The following example generates the virtual/copy-matched profile once.

```python
profile = "virtual_copy_matched"

pub_batches = []
for parameters in generation_settings[profile]:
    pubs, intermediates = generate_virtual_pubs(
        backend=backend, **parameters
    )
    pub_batches.append((pubs, intermediates))
```

For hardware accuracy targeted, select `accuracy_targeted_hardware` and
replace the generator call with `generate_accuracy_targeted_pubs`.
The same loop then creates the three time batches recorded in the JSON.
For new measurement/reset noiseless inputs, select
`accuracy_targeted_noiseless` and use `generate_accuracy_targeted_pubs`.
Execute those PUBs with the newly generated noiseless example below.
To run the archived noiseless inputs, skip generation and use the saved-PUB
example below.

### Returned data

The return value is `(pubs, intermediates)`. The archived inputs and
aggregation code use the following data structure:

```text
# One entry in intermediates:
(time, virtual_pubs, conventional_pubs, overhead, weights)

# One Estimator PUB:
(circuit, observable, None, precision)
```

PUB order is time, then virtual components, then conventional results.
Each component contributes an X PUB followed by a Y PUB.
Virtual weights use randomized shot rounding and truncation;
the surviving weights are not renormalized.

## Run on hardware and save

Use this example for `virtual_copy_matched` or `accuracy_targeted_hardware`.
It runs each generated batch using the hardware options and repetition count
from the execution file. Each repetition uses the same PUBs; generation is
not repeated inside this loop.

```python
import json

from qiskit_ibm_runtime import EstimatorOptions, RuntimeEncoder

options = EstimatorOptions(**execution_settings["options"])

for pubs, intermediates in pub_batches:
    for _ in range(execution_settings["repetitions"]):
        job = run_hardware(pubs, backend, options)
        folder = save_hardware_inputs(
            pubs, intermediates, job, output_dir="data/hardware"
        )

        result = job.result()
        with (folder / "runtime_result.json").open("w") as file:
            json.dump(result, file, cls=RuntimeEncoder)
```

`save_hardware_inputs` creates a `YYYY-MM-DD-job_id` folder and returns
its path. It writes `pubs.pkl`, `intermediates.pkl`, `gate_profile.csv`,
`qubit_profile.csv`, and `record.json`. The final two lines above save
the returned Runtime result separately.

`record.json` contains the job ID, date, and Python/Qiskit/Runtime versions.

## Run newly generated noiseless PUBs

For `accuracy_targeted_noiseless`, execute the generated `pub_batches`
with `run_noiseless`. This also works for newly generated virtual/copy-matched
PUBs. The list retains each raw result with its aggregation inputs.

```python
simulation_results = []
for pubs, intermediates in pub_batches:
    for _ in range(execution_settings["repetitions"]):
        result = run_noiseless(pubs, backend).result()
        simulation_results.append((intermediates, result))
```

Use `RuntimeEncoder` to write raw results to JSON, as in the saved-PUB
example below. Choose the generated-PUB or saved-PUB workflow according to
which inputs you want to execute.

## Run noiseless simulations from saved PUBs

Reuse the archived PUBs and select a backend whose target is compatible
with them. The input folder below contains virtual and copy-matched PUBs.
Use the backend and repetition count loaded above; `options` is
not used by `run_noiseless`. New runs are saved under
`data/noiseless/reruns/`, with their own job IDs.

```python
import json
import pickle
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from qiskit_ibm_runtime import RuntimeEncoder

input_folder = Path("data/noiseless/virtual_copy_matched")
with (input_folder / "pubs.pkl").open("rb") as file:
    pubs = pickle.load(file)
with (input_folder / "intermediates.pkl").open("rb") as file:
    intermediates = pickle.load(file)

for _ in range(execution_settings["repetitions"]):
    simulation_job = run_noiseless(pubs, backend)
    simulation_folder = Path("data/noiseless/reruns") / simulation_job.job_id()
    simulation_folder.mkdir(parents=True, exist_ok=True)

    for filename, value in [("pubs.pkl", pubs), ("intermediates.pkl", intermediates)]:
        with (simulation_folder / filename).open("wb") as file:
            pickle.dump(value, file)

    record = {
        "job_id": simulation_job.job_id(),
        "date": datetime.now().isoformat(),
        "python_version": platform.python_version(),
        "qiskit_version": version("qiskit"),
        "qiskit_ibm_runtime_version": version("qiskit-ibm-runtime"),
        "qiskit_aer_version": version("qiskit-aer"),
        "parameters": {
            "mode": "noiseless",
            "algorithms": ["virtual", "copy_matched"],
            "backend_name": backend.name,
            "input_folder": input_folder.as_posix(),
            "execution": {"seed_simulator": None},
        },
    }
    with (simulation_folder / "record.json").open("w") as file:
        json.dump(record, file, indent=4)

    simulation_result = simulation_job.result()
    with (simulation_folder / "runtime_result.json").open("w") as file:
        json.dump(simulation_result, file, cls=RuntimeEncoder)
```

`run_noiseless` uses `AerSimulator(target=backend.target)` without a device
noise model and keeps each PUB's precision setting. The wrapper currently
does not set a simulator sampling seed; `null` in the record documents that
choice. The generation seed controls circuit/shot-allocation generation and
is different from a simulator sampling seed.

For accuracy-targeted simulations, use `data/noiseless/accuracy_targeted`
as the input folder and `["accuracy_targeted"]` as the algorithm list.
The input path records the origin of the saved PUBs; missing historical
generation parameters are not inferred.

## Aggregate and mitigate results

`summary_results(intermediates, result, need_conventional)` returns a
DataFrame indexed by time. It combines the returned X/Y expectation values
and computes their squared magnitude for each run. It reads `.data.evs`: for
hardware this corresponds to the `ibm` series; for a noiseless simulator
it is the unmitigated output.

Set `need_conventional=True` for virtual plus copy matched, and also for
accuracy-targeted-only data. Use `False` for virtual-only data.
For accuracy-targeted-only data, use the conventional columns such as
`cprob`; the retained notebook function also returns zero-valued virtual columns.

`mitigate_result(result, intermediates)` combines the noise-factor data and
fits X and Y separately. It returns a list of dictionaries, one per time
point. The default fits are exponential for virtual and copy matched.
Use `conventional_method="linear"` for accuracy targeted.
The fit method arguments are `"linear"` and `"exponential"`.

Read one of the archived virtual/copy-matched hardware jobs as follows:

```python
import json
import pickle
from pathlib import Path

from qiskit_ibm_runtime import RuntimeDecoder

folder = Path("data/hardware/2026-07-30-d9lge72br2fc73e8lme0")
with (folder / "runtime_result.json").open() as file:
    result = json.load(file, cls=RuntimeDecoder)
with (folder / "intermediates.pkl").open("rb") as file:
    intermediates = pickle.load(file)

ibm_values = summary_results(intermediates, result, need_conventional=True)
zne_values = mitigate_result(result, intermediates)
```

Both functions preserve the saved time t, not t/pi, and process one run.
Average the per-run probabilities and calculate their sample standard
deviation only after collecting the repeated runs.

## Dependencies

The modules use NumPy, SciPy, pandas, Qiskit, qiskit-ibm-runtime, and
qiskit-aer. Hardware execution uses the caller's configured IBM backend.
