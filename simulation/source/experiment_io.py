"""Save hardware inputs and the backend metadata recorded for an experiment."""

from collections import Counter
import datetime
import json
from pathlib import Path
import pickle
import platform

import pandas as pd
from qiskit import __version__ as qiskit_version
from qiskit_ibm_runtime import __version__ as qiskit_ibm_runtime_version


def save_hardware_inputs(pubs, intermediates, job, output_dir="."):
    """Save inputs and metadata in a dated job folder and return its Path.

    The folder contains pubs.pkl, intermediates.pkl, gate_profile.csv,
    qubit_profile.csv, and record.json. Runtime results are saved separately.
    """
    job_id = job.job_id()
    folder = Path(output_dir) / f"{datetime.datetime.now():%Y-%m-%d}-{job_id}"
    folder.mkdir(parents=True, exist_ok=True)

    with (folder / "pubs.pkl").open("wb") as file:
        pickle.dump(pubs, file)
    with (folder / "intermediates.pkl").open("wb") as file:
        pickle.dump(intermediates, file)

    properties = job.backend().properties()
    qubit_profile = _qubit_profile(pubs, properties)
    gate_profile = _gate_profile(pubs, properties)
    qubit_profile.to_csv(folder / "qubit_profile.csv", index=False)
    gate_profile.to_csv(folder / "gate_profile.csv", index=False)

    record = {
        "job_id": job_id,
        "date": datetime.datetime.now().isoformat(),
        "qiskit_version": qiskit_version,
        "python_version": platform.python_version(),
        "qiskit_ibm_runtime_version": qiskit_ibm_runtime_version,
    }
    with (folder / "record.json").open("w") as file:
        json.dump(record, file, indent=4)

    return folder


def _gate_profile(pubs, properties):
    """Collect gate counts and calibration values for each PUB."""
    profiles = []
    for pub_id, pub in enumerate(pubs):
        circuit = pub[0]
        counts = Counter()
        for instruction in circuit.data:
            gate = instruction.operation.name
            qubits = tuple(circuit.find_bit(q).index for q in instruction.qubits)
            if gate in {"barrier", "delay"}:
                continue
            counts[(gate, qubits)] += 1

        rows = []
        for (gate, qubits), count in sorted(counts.items()):
            try:
                gate_error = properties.gate_error(gate, qubits)
            except Exception:
                gate_error = None
            try:
                gate_length = properties.gate_length(gate, qubits)
            except Exception:
                gate_length = None

            rows.append({
                "gate": gate,
                "physical_qubits": qubits,
                "num_calls": count,
                "gate_error": gate_error,
                "gate_length_ns": gate_length * 1e9 if gate_length is not None else None,
            })

        profile = pd.DataFrame(rows)
        profile["pub_id"] = pub_id
        profiles.append(profile)

    return pd.concat(profiles, ignore_index=True)


def _qubit_profile(pubs, properties):
    """Collect calibration values for qubits with single-qubit instructions."""
    profiles = []
    for pub_id, pub in enumerate(pubs):
        circuit = pub[0]
        used_qubits = set()
        for instruction in circuit.data:
            qubits = [circuit.find_bit(q).index for q in instruction.qubits]
            if len(qubits) == 1:
                used_qubits.add(qubits[0])

        rows = []
        for qubit in sorted(used_qubits):
            rows.append({
                "physical_qubit": qubit,
                "T1_us": properties.t1(qubit) * 1e6,
                "T2_us": properties.t2(qubit) * 1e6,
                "readout_error": properties.readout_error(qubit),
                "readout_length_us": properties.readout_length(qubit) * 1e6,
            })

        profile = pd.DataFrame(rows)
        profile["pub_id"] = pub_id
        profiles.append(profile)

    return pd.concat(profiles, ignore_index=True)
