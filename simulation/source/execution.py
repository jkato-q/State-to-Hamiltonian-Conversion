"""Run Estimator PUBs on IBM hardware or a noiseless simulator."""

from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import EstimatorV2


def run_hardware(pubs, backend, options):
    """Submit PUBs to the supplied IBM backend and return the Runtime job."""
    estimator = EstimatorV2(mode=backend, options=options)
    job = estimator.run(pubs)
    return job


def run_noiseless(pubs, backend):
    """Run PUBs without a noise model, using the supplied backend's target.

    Return the simulator job. Each PUB keeps its original precision setting.
    """
    simulator = AerSimulator(target=backend.target)
    estimator = EstimatorV2(mode=simulator)
    job = estimator.run(pubs)
    return job
