"""Controlled partial-SWAP and LCS circuits used in the experiments."""


import numpy as np
from qiskit import QuantumCircuit


class CPartialSwapV3(QuantumCircuit):
    def __init__(self, theta, ctrl_state='1', name=None):
        """Controlled partial swap gate with Rz gates (without Rzz).
        Implementation tuned for backends with nearest neighbor connectivity.
        Args:
            theta (float): rotation angle for the controlled swap gate.
            ctrl_state (str, optional): control state Default is '1'.
            name (str, optional): name of the gate. Default is 'cpswap(theta)'.
        """
        self.theta = theta
        self.name = name if name else f'cpswap({theta:.2f})'
        super().__init__(3, name=self.name)

        global_phase = theta / 4
        qc = QuantumCircuit(3, name=self.name)

        if ctrl_state == '0':
            qc.x(0)
        qc.cx(2, 1)
        qc.h(2)

        qc.cx(0, 2)
        qc.rz(theta/2, 2)
        qc.cx(1, 2)
        qc.rz(-theta/2, 2)

        qc.rz(theta/2, 0)
        qc.rz(-theta/2, 1)

        qc.cx(0, 2)
        qc.rz(theta/2, 2)
        qc.cx(1, 2)
        qc.rz(-theta/2, 2)

        qc.cx(0, 1)
        qc.rz(theta/2, 1)
        qc.cx(0, 1)

        qc.h(2)
        qc.cx(2, 1)
        if ctrl_state == '0':
            qc.x(0)
        self.append(qc.to_gate(label=self.name), range(3))
        self.global_phase += global_phase
        self._reverse = reverse_order(qc)
        self._reverse.global_phase += global_phase

    def reverse(self,) -> QuantumCircuit:
        """output circuit with reversed order of gates
        Returns:
            QuantumCircuit: reversed circuit
        """
        return self._reverse


class CSwapLCSV3(QuantumCircuit):
    def __init__(self, theta, ctrl_state='1', name=None):
        """Controlled swap gate with LCS phase theta.
           Uses CPartialSwapV3 with Rz gates and nearest-neighbor connectivity.
        Args:
            theta (float): rotation angle for the LCS.
            ctrl_state (str, optional): control state Default is '1'.
            name (str, optional): name of the gate. Default is 'cswap'.
        """
        self.name = name if name else f'cswap({theta:.2f})'
        self.theta = theta

        super().__init__(3, name=self.name)
        qc = QuantumCircuit(3,)
        qc.p(theta=theta-np.pi/2, qubit=0)
        pcswap = CPartialSwapV3(theta=np.pi/2, ctrl_state=ctrl_state)
        qc.append(pcswap.decompose(reps=1).to_gate(), range(3))
        self.append(qc.to_gate(), range(3))

        self._reverse = QuantumCircuit(3,)
        self._reverse.append(pcswap.reverse(), range(3))
        self._reverse.p(theta=theta-np.pi/2, qubit=0)

    def reverse(self,) -> QuantumCircuit:
        """output circuit with reversed order of gates
        Returns:
            QuantumCircuit: reversed circuit
        """
        return self._reverse


def reverse_order(circuit: QuantumCircuit) -> QuantumCircuit:
    """ output circuit with reversed order of gates 
    Args:
        circuit (QuantumCircuit): input circuit

    Returns:
        QuantumCircuit: reversed circuit
    """
    new_circuit = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for instr in reversed(circuit.data):
        new_circuit.append(instr)
    return new_circuit
