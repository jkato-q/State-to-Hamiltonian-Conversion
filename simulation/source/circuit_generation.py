"""Create Estimator PUBs for the three experimental algorithms.

Both public generators return (pubs, intermediates). Each intermediate retains
the original five-element tuple:
(time, virtual_pubs, conventional_pubs, overhead, weights).
PUBs are ordered by time, then virtual components, then conventional results.
Every component contributes an X PUB followed by a Y PUB.
"""

import numpy as np
from scipy import stats

from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, TGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

from .cswap import CPartialSwapV3, CSwapLCSV3


DEFAULT_SEED = 2026


def generate_virtual_pubs(
    shots,
    prep_angle,
    backend,
    times,
    include_copy_matched=False,
    search_layout=False,
    prepare_data_first=True,
    seed=DEFAULT_SEED,
    layout_trials=1,
    target_cz_counts=None,
):
    """Generate virtual PUBs, optionally with the copy-matched comparison.

    The copy count at each time is ceil(time**2). shots sets the reference
    precision; virtual components receive their original weighted allocation.
    If search_layout is enabled, try layout_trials seeds and stop when the
    corresponding target_cz_counts entry is reached (default: one CZ).
    Reuse the selected initial layout for all PUBs at the same time.
    prep_angle specifies the initial system state's RX rotation.
    """
    if target_cz_counts is None:
        target_cz_counts = np.ones_like(times)

    pubs = []
    intermediates = []
    for time, target_cz in zip(times, target_cz_counts):
        intermediate = _generate_pubs_at_time(
            time=float(time),
            num_copies=int(np.ceil(time**2)),
            shots=shots,
            prep_angle=float(prep_angle),
            backend=backend,
            include_virtual=True,
            include_conventional=include_copy_matched,
            search_layout=search_layout,
            prepare_data_first=prepare_data_first,
            seed=seed,
            target_cz=target_cz,
            layout_trials=layout_trials,
        )
        intermediates.append(intermediate)
        _, virtual_pubs, conventional_pubs, _, _ = intermediate
        pubs.extend(virtual_pubs)
        if include_copy_matched:
            pubs.extend(conventional_pubs)
    return pubs, intermediates


def generate_accuracy_targeted_pubs(
    shots,
    prep_angle,
    backend,
    times,
    search_layout=False,
    prepare_data_first=True,
    target_accuracy=None,
    seed=DEFAULT_SEED,
    layout_trials=1,
    target_cz_counts=None,
    use_measurement_reset=False,
):
    """Generate conventional PUBs with an accuracy-dependent copy count.

    The copy count is ceil(time**2 / target_accuracy). When target_accuracy
    is omitted, retain the original default sqrt(1 / shots).
    use_measurement_reset reuses one data qubit by measuring and resetting it
    after each partial SWAP. This option bypasses the initial-layout search.
    """
    if target_accuracy is None:
        target_accuracy = np.sqrt(1 / shots)
    if target_cz_counts is None:
        target_cz_counts = np.ones_like(times)

    pubs = []
    intermediates = []
    for time, target_cz in zip(times, target_cz_counts):
        intermediate = _generate_pubs_at_time(
            time=float(time),
            num_copies=int(np.ceil(time**2 / target_accuracy)),
            shots=shots,
            prep_angle=float(prep_angle),
            backend=backend,
            include_virtual=False,
            include_conventional=True,
            search_layout=search_layout,
            prepare_data_first=prepare_data_first,
            seed=seed,
            target_cz=target_cz,
            layout_trials=layout_trials,
            use_measurement_reset=use_measurement_reset,
        )
        intermediates.append(intermediate)
        _, _, conventional_pubs, _, _ = intermediate
        pubs.extend(conventional_pubs)
    return pubs, intermediates


def _generate_pubs_at_time(
    time,
    num_copies,
    shots,
    prep_angle,
    backend,
    include_virtual=True,
    include_conventional=True,
    search_layout=False,
    prepare_data_first=True,
    seed=DEFAULT_SEED,
    target_cz=1,
    layout_trials=1,
    use_measurement_reset=False,
):
    """Prepare the states and compile all PUBs for one time point."""
    initial_state = RXGate(prep_angle)
    magic_state = QuantumCircuit(1)
    magic_state.h(0)
    magic_state.append(TGate(), [0])
    data_state = magic_state.to_gate(label="H")

    if use_measurement_reset:
        search_layout = False

    if search_layout:
        initial_layout, selected_seed = _select_initial_layout(
            time=time,
            num_copies=num_copies,
            initial_state=initial_state,
            data_state=data_state,
            shots=shots,
            backend=backend,
            alternate_gate_order=True,
            prepare_data_first=prepare_data_first,
            for_virtual=include_virtual,
            seed=seed,
            target_cz=target_cz,
            layout_trials=layout_trials,
        )
    else:
        initial_layout = None
        selected_seed = seed

    pass_manager = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        seed_transpiler=selected_seed,
        initial_layout=initial_layout,
    )

    if include_virtual:
        virtual_pubs, overhead, weights = _build_virtual_pubs(
            time=time,
            num_copies=num_copies,
            initial_state=initial_state,
            data_state=data_state,
            shots=shots,
            pass_manager=pass_manager,
            alternate_gate_order=True,
            minimum_shots=np.sqrt(shots),
            prepare_data_first=prepare_data_first,
            seed=selected_seed,
        )
    else:
        virtual_pubs, overhead, weights = [], 1, []

    if include_conventional:
        if use_measurement_reset:
            conventional_pubs, _, _ = _build_conventional_pubs_with_reset(
                time=time,
                num_copies=num_copies,
                initial_state=initial_state,
                data_state=data_state,
                shots=shots,
                pass_manager=pass_manager,
                alternate_gate_order=True,
            )
        else:
            conventional_pubs, _, _ = _build_conventional_pubs(
                time=time,
                num_copies=num_copies,
                initial_state=initial_state,
                data_state=data_state,
                shots=shots,
                pass_manager=pass_manager,
                alternate_gate_order=True,
                prepare_data_first=prepare_data_first,
            )
    else:
        conventional_pubs = []

    return time, virtual_pubs, conventional_pubs, overhead, weights


def _select_initial_layout(
    time,
    num_copies,
    initial_state,
    data_state,
    shots,
    backend,
    alternate_gate_order=True,
    prepare_data_first=True,
    for_virtual=True,
    seed=DEFAULT_SEED,
    target_cz=1,
    layout_trials=10,
):
    """Select a low-CZ initial layout and its seed."""
    best_seed = seed
    best_cz_count = np.inf
    best_layout = None

    for attempt in range(layout_trials):
        pass_manager = generate_preset_pass_manager(
            optimization_level=3,
            backend=backend,
            seed_transpiler=seed + attempt,
        )
        if for_virtual:
            # The original search uses a component receiving at least half
            # the reference shot budget to choose the shared layout.
            pubs, _, _ = _build_virtual_pubs(
                time=time,
                num_copies=num_copies,
                initial_state=initial_state,
                data_state=data_state,
                shots=shots,
                pass_manager=pass_manager,
                alternate_gate_order=alternate_gate_order,
                minimum_shots=int(shots / 2),
                prepare_data_first=prepare_data_first,
                seed=seed + attempt,
            )
        else:
            pubs, _, _ = _build_conventional_pubs(
                time=time,
                num_copies=num_copies,
                initial_state=initial_state,
                data_state=data_state,
                shots=shots,
                pass_manager=pass_manager,
                alternate_gate_order=alternate_gate_order,
                prepare_data_first=prepare_data_first,
            )

        cz_count = pubs[0][0].count_ops()["cz"]
        initial_layout = pubs[0][0].layout.initial_index_layout(
            filter_ancillas=True
        )
        if cz_count < best_cz_count:
            best_cz_count = cz_count
            best_seed = seed + attempt
            best_layout = initial_layout
        if cz_count <= target_cz:
            break

    return best_layout, best_seed


def _build_conventional_pubs(
    time,
    num_copies,
    initial_state,
    data_state,
    shots,
    pass_manager=None,
    alternate_gate_order=False,
    prepare_data_first=True,
):
    """Build conventional X/Y PUBs using a separate qubit for each copy."""
    if num_copies < 1:
        num_copies = int(np.ceil(time**2))
    step_angle = time / num_copies if abs(num_copies) > 1e-6 else 1
    num_qubits = 2 + num_copies
    data_qubits = range(2, num_qubits)
    observables = SparsePauliOp.from_list([
        ("I" * (num_qubits - 1) + "X", 1),
        ("I" * (num_qubits - 1) + "Y", 1),
    ])

    circuit = QuantumCircuit(num_qubits)
    circuit.h(0)
    circuit.append(initial_state, [1])
    if prepare_data_first:
        for qubit in data_qubits:
            circuit.append(data_state, [qubit])

    for index, qubit in enumerate(data_qubits):
        if not prepare_data_first:
            circuit.append(data_state, [qubit])
        partial_swap = CPartialSwapV3(theta=step_angle)
        if alternate_gate_order and index % 2:
            partial_swap = partial_swap.reverse()
        circuit.append(partial_swap, [0, 1, qubit])

    if pass_manager is not None:
        circuit = pass_manager.run(circuit)
        layout = getattr(circuit, "layout", None) or getattr(
            circuit, "_layout", None
        )
        if layout is not None:
            observables = observables.apply_layout(layout)

    precision = 1 / np.sqrt(shots)
    pubs = [
        (circuit, observables[0], None, precision),
        (circuit, observables[1], None, precision),
    ]
    return pubs, 1, [1]


def _build_conventional_pubs_with_reset(
    time,
    num_copies,
    initial_state,
    data_state,
    shots,
    pass_manager=None,
    alternate_gate_order=False,
):
    """Build conventional X/Y PUBs with measurement and data-qubit reset."""
    if num_copies < 1:
        num_copies = int(np.ceil(time**2))
    step_angle = time / num_copies if abs(num_copies) > 1e-6 else 1
    observables = SparsePauliOp.from_list([("IIX", 1), ("IIY", 1)])

    circuit = QuantumCircuit(3, num_copies)
    circuit.h(0)
    circuit.append(initial_state, [1])
    for index in range(num_copies):
        circuit.append(data_state, [2])
        partial_swap = CPartialSwapV3(theta=step_angle)
        if alternate_gate_order and index % 2:
            partial_swap = partial_swap.reverse()
        circuit.append(partial_swap, [0, 1, 2])
        circuit.measure([2], [index])
        circuit.reset([2])

    if pass_manager is not None:
        circuit = pass_manager.run(circuit)
        layout = getattr(circuit, "layout", None) or getattr(
            circuit, "_layout", None
        )
        if layout is not None:
            observables = observables.apply_layout(layout)

    precision = 1 / np.sqrt(shots)
    pubs = [
        (circuit, observables[0], None, precision),
        (circuit, observables[1], None, precision),
    ]
    return pubs, 1, [1]


def _build_virtual_pubs(
    time,
    num_copies,
    initial_state,
    data_state,
    shots,
    pass_manager=None,
    alternate_gate_order=True,
    minimum_shots=1,
    prepare_data_first=True,
    seed=DEFAULT_SEED,
):
    """Build weighted virtual components and their X/Y PUBs."""
    if num_copies < 1:
        num_copies = int(np.ceil(time**2))
    num_qubits = 2 + num_copies
    data_qubits = range(2, num_qubits)
    step_angle = time / num_copies if abs(num_copies) > 1e-6 else 1
    partial_angle = (
        np.arccos(1 / np.sqrt(1 + step_angle**2)) * np.sign(time)
    )
    step_overhead = np.sqrt(1 + step_angle**2) + np.sqrt(
        (np.cos(step_angle) - 1)**2 + (np.sin(step_angle) - step_angle)**2
    )
    swap_phase = np.angle(np.exp(-1j * step_angle) - 1 + 1j * step_angle)
    partial_probability = np.sqrt(1 + step_angle**2) / step_overhead
    overhead = step_overhead**num_copies
    observables = SparsePauliOp.from_list([
        ("I" * (num_qubits - 1) + "X", 1),
        ("I" * (num_qubits - 1) + "Y", 1),
    ])

    pubs = []
    weights = []
    rng = np.random.default_rng(seed=seed)
    for num_swaps in range(num_copies + 1):
        component_probability = stats.binom.pmf(
            num_swaps, num_copies, 1 - partial_probability
        )
        allocated_shots = int(np.floor(
            component_probability * shots * overhead**2 + rng.uniform(0, 1)
        ))
        if allocated_shots < minimum_shots:
            continue

        circuit = QuantumCircuit(num_qubits)
        circuit.h(0)
        circuit.append(initial_state, [1])
        if prepare_data_first:
            for qubit in data_qubits:
                circuit.append(data_state, [qubit])

        for index, qubit in enumerate(data_qubits):
            if not prepare_data_first:
                circuit.append(data_state, [qubit])
            if num_swaps <= index:
                swap = CPartialSwapV3(theta=partial_angle)
            else:
                swap = CSwapLCSV3(theta=-swap_phase)
            if alternate_gate_order and index % 2:
                swap = swap.reverse()
            circuit.append(swap, [0, 1, qubit])

        if pass_manager is not None:
            circuit = pass_manager.run(circuit)
            layout = getattr(circuit, "layout", None) or getattr(
                circuit, "_layout", None
            )
            if layout is not None:
                observables_for_circuit = observables.apply_layout(layout)
            else:
                observables_for_circuit = observables
        else:
            observables_for_circuit = observables

        precision = 1 / np.sqrt(allocated_shots)
        pubs.append((circuit, observables_for_circuit[0], None, precision))
        pubs.append((circuit, observables_for_circuit[1], None, precision))
        weights.append(allocated_shots / shots / overhead**2)

    return pubs, overhead, weights
