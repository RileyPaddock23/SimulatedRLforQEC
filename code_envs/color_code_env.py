"""
Color Code Environments with Drift Injection (minimal)
======================================================
Color code memory experiments on top of the generic `QECCodeEnv` (see qec_env.py for
the noise and drift model):
  - `ColorCodeEnv`: distance-d triangular (6.6.6) color code, stim's "color_code:memory_xyz"
  - `ColorCode488Env`: distance-5 square-octagon (4.8.8) color code, hand-built by `cc488`
Color code errors don't decompose into matchable edges, so both are decoded with BP+OSD.
"""

import stim

from code_envs.qec_env import GeneratedCodeEnv

#for the generation of memory experiment stim circuit from parity check matrices
from qldpc import codes, circuits
from qldpc.objects import Pauli


class ColorCodeEnv(GeneratedCodeEnv):
    """Color code (XYZ memory) with continuous hardware drift and local factor-graph masking."""
    code_task = "color_code:memory_xyz"
    default_decoder = "bposd"  # T.S 10/14 swapped out pymatching for a stimbposd decoder



class cc488:
    """
    Stim circuit for the distance-5 square-octagon (4.8.8) color code, Z-basis memory.
    Only the Z stabilizers are measured for now, so only X errors are detected.
    """

    def __init__(self, rounds: int):
       self.H = [[1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #1
                 [1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #2
                 [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0], #3
                 [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0], #4
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0], #5
                 [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1], #6
                 [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], #7
                ]
       self.code = codes.CSSCode(code_x=self.H, code_z=self.H)


    def build_circuit(self) -> stim.Circuit:
        """ The noiseless memory circuit; noise is added by the backend. """
        return circuits.get_memory_experiment(self.code, num_rounds=5, basis=Pauli.Z)

class cc488_CXonly:
    """
    Stim circuit for the distance-5 square-octagon (4.8.8) color code, Z-basis memory.
    Only the Z stabilizers are measured for now, so only X errors are detected.
    """

    def __init__(self, rounds: int):
        self.rounds = rounds
        self.num_data_qubits = 17
        self.data_qubit_indices = range(0, 17)
        self.Z_ancilla_indices = range(17, 25)
        self.X_ancilla_indices = range(25, 33)  # not used until X stabilizers are added
        self.all_ancilla_indices = range(17,33)

        # dictionary where the key is the CNOT (data, ancilla) pair and the value is the timeslice to draw it in
        self.all_stabs = {(0, 17): 1, (1, 17): 2, (2, 17): 3, (3, 17): 4,       # red stab 1 (square) Z
                          (4, 19): 1, (5, 19): 2, (8, 19): 3, (9, 19): 4,       # red stab 2 (square) Z
                          (6, 21): 1, (7, 21): 2, (10, 21): 3, (11, 21): 4,     # red stab 3 (square) Z
                          (0, 18): 4, (2, 18): 6, (4, 18): 7, (5, 18): 8,       # green stab 1 (boundary octagon) Z
                          (8, 22): 1, (9, 22): 2, (12, 22): 3, (13, 22): 4,     # green stab 2 (boundary octagon) Z
                          (10, 23): 1, (11, 23): 2, (14, 23): 3, (15, 23): 4,   # green stab 3 (boundary octagon) Z
                          (2, 20): 1, (3, 20): 2, (5, 20): 3, (6, 20): 4,       # blue stab 1 (full octagon) Z
                            (9, 20): 5, (10, 20): 6, (13, 20): 7, (14, 20): 8,
                          (7, 24): 1, (11, 24): 5, (15, 24): 7, (16, 24): 8,    # blue stab 2 (boundary octagon) Z

                          (0, 25): 2, (1, 25): 3, (2, 25): 4, (3, 25): 5,       # red stab 1 (square) X
                          (4, 27): 2, (5, 27): 3, (8, 27): 4, (9, 27): 5,       # red stab 2 (square) X
                          (6, 29): 2, (7, 29): 3, (10, 29): 4, (11, 29): 5,     # red stab 3 (square) X
                          (0, 26): 5, (2, 26): 7, (4, 26): 8, (5, 26): 9,       # green stab 1 (boundary octagon) X
                          (8, 30): 2, (9, 30): 3, (12, 30): 4, (13, 30): 5,     # green stab 2 (boundary octagon) X
                          (10, 31): 2, (11, 31): 3, (14, 31): 4, (15, 31): 5,   # green stab 3 (boundary octagon) X
                          (2, 28): 2, (3, 28): 3, (5, 28): 4, (6, 28): 5,       # blue stab 1 (full octagon) X
                            (9, 28): 6, (10, 28): 7, (13, 28): 8, (14, 28): 9,
                          (7, 32): 2, (11, 32): 6, (15, 32): 8, (16, 32): 9,    # blue stab 2 (boundary octagon) X
                          }

        # data qubits in each Z stabilizer, keyed by its ancilla
        self.Z_stabs = {a: sorted(d for d, anc in self.all_stabs if anc == a) for a in self.Z_ancilla_indices}
        self.X_stabs = {a: sorted(d for d, anc in self.all_stabs if anc == a) for a in self.X_ancilla_indices}

    def stabilizers(self, first_round: bool = False) -> stim.Circuit:
        """
        One round of Z stabilizer measurements, each compared to the previous round. In the
        first round the ancillas start from a reset rather than a measurement, so the
        stabilizers are deterministically +1 and each detector is the measurement alone.
        The readout gets its own moment and the round ends on a TICK, so idling is placed right.
        """
        c = stim.Circuit()
        sorted_stabs = sorted(self.all_stabs.items(), key=lambda item: item[1])

        c.append("H", list(self.X_ancilla_indices))

        prev_time = sorted_stabs[0][1]
        for (q1, q2), time in sorted_stabs:
            #when q2 < 25, its a Z stabilizer: q1 is the control and q2 is the target
            #when q2 >= 25, its an X stabilizer and q2 is now the control
            if time != prev_time:
                c.append("TICK")  # next timeslice
                prev_time = time
            if q2 <= 24:
                c.append("CNOT", (q1, q2))
            else:
                c.append("CNOT", (q2,q1))

        c.append("TICK")

        c.append("H", list(self.X_ancilla_indices))
        c.append("MR", self.all_ancilla_indices)

        num_stabs = len(self.all_ancilla_indices)
        num_Z = len(self.Z_ancilla_indices)

        #just draw in Z detectors
        for i in range(num_Z):
            if first_round:
                c.append("DETECTOR", [stim.target_rec(-i - 1 - num_Z)]) #subtract num_Z because it equals num_X and we need to go past all the X stabilizer measurments
            else:
                c.append("DETECTOR", [stim.target_rec(-i - 1), stim.target_rec(-i - num_stabs - 1)])
        c.append("TICK")

        return c

    def final_round(self, c: stim.Circuit) -> stim.Circuit:
        """
        Appends the data qubit readout to c (which must hold the earlier rounds, since the
        detectors look back at the last stabilizer measurements) and returns it.
        """
        c.append("M", self.data_qubit_indices)

        # each stabilizer's data parity, compared to its ancilla's last measurement
        num_stabs = len(self.all_ancilla_indices)
        for k, ancilla in enumerate(self.Z_ancilla_indices):
            target_recs = [stim.target_rec(i - self.num_data_qubits) for i in self.Z_stabs[ancilla]]
            target_recs.append(stim.target_rec(k - num_stabs - self.num_data_qubits))
            c.append("DETECTOR", target_recs)

        # the logical Z is the parity of all data qubits
        obs_rec = [stim.target_rec(-i - 1) for i in range(self.num_data_qubits)]
        c.append("OBSERVABLE_INCLUDE", obs_rec, 0)

        return c

    def build_circuit(self) -> stim.Circuit:
        """The noiseless memory circuit; noise is added by the backend."""
        if self.rounds < 1:
            raise ValueError("cc488 needs at least one round of stabilizer measurements")
        c = stim.Circuit()
        # a reset rather than MR: a noisy reference measurement would mimic a data error on
        # corner qubit 16 (in only one stabilizer), giving weight-2 logical errors
        c.append("R", list(self.data_qubit_indices) + list(self.all_ancilla_indices))
        c.append("TICK")
        c.append(self.stabilizers(first_round=True))
        c.append(self.stabilizers() * (self.rounds - 1))
        return self.final_round(c)


class ColorCode488Env(GeneratedCodeEnv):
    """4.8.8 (square-octagon) color code (Z memory) with continuous hardware drift and local factor-graph masking."""
    default_decoder = "bposd"

    def make_circuit(self) -> stim.Circuit:
        if self.distance != 5:
            raise ValueError(f"cc488 only implements distance 5, got distance={self.distance}")
        return cc488_CXonly(self.rounds).build_circuit()

class cc4612:
    """
    Stim circuit for the distance-5 square-hexagon-dodecagon (4.6.12) color code, Z-basis memory.
    Only the Z stabilizers are measured for now, so only X errors are detected.
    """

    def __init__(self, rounds: int):
                # 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
       self.H = [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #1
                 [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #2
                 [0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #3
                 [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #4
                 [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], #5
                 [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0], #6
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], #7
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0], #8
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0], #9
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0], #10
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0], #11
                 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1], #12
                ]
       self.code = codes.CSSCode(code_x=self.H, code_z=self.H)


    def build_circuit(self) -> stim.Circuit:
        """The noiseless memory circuit; noise is added by the backend."""
        return circuits.get_memory_experiment(self.code, num_rounds=5, basis=Pauli.Z)

class ColorCode4612Env(GeneratedCodeEnv):
    """4.6.12 (square-octagon) color code (Z memory) with continuous hardware drift and local factor-graph masking."""
    default_decoder = "bposd"

    def make_circuit(self) -> stim.Circuit:
        if self.distance != 5:
            raise ValueError(f"cc4612 only implements distance 5, got distance={self.distance}")
        return cc4612(self.rounds).build_circuit()
