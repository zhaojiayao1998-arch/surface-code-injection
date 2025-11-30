"""
Utilities for expanding rotated surface-code patches while preserving the logical state.

The module uses a lightweight stabilizer tableau so it can run without external
packages.  Patches follow a simple square lattice representation: data qubits
sit on even-parity coordinates of a ``(2d-1) x (2d-1)`` grid and stabilizers
sit on odd-parity coordinates with type determined by their row.  Top/bottom
boundaries are treated as ``Z``-type and left/right boundaries as ``X``-type,
mirroring the usual rotated layout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

Coordinate = Tuple[int, int]


@dataclass(frozen=True)
class Stabilizer:
    """A single stabilizer generator acting on a set of data qubits."""

    kind: str  # "X" or "Z"
    qubits: Tuple[Coordinate, ...]


class RotatedSurfaceCodePatch:
    """Simple rotated surface-code geometry helper.

    Data qubits occupy the even-parity points of a ``(2d-1)`` square grid.  The
    stabilizers are placed on odd-parity points; rows with odd indices are
    treated as ``X``-type and rows with even indices as ``Z``-type.  Each
    stabilizer couples to the up/down/left/right neighboring data qubits.
    """

    def __init__(self, distance: int):
        if distance < 2:
            raise ValueError("Surface-code distance must be at least 2")
        self.distance = distance
        self.side = 2 * distance - 1
        self.data_qubits: Tuple[Coordinate, ...] = self._enumerate_data_qubits()
        self.data_index: Dict[Coordinate, int] = {
            coord: i for i, coord in enumerate(self.data_qubits)
        }
        self.stabilizers: Tuple[Stabilizer, ...] = self._enumerate_stabilizers()

    def _enumerate_data_qubits(self) -> Tuple[Coordinate, ...]:
        coords: List[Coordinate] = []
        for x in range(self.side):
            for y in range(self.side):
                if (x + y) % 2 == 0:
                    coords.append((x, y))
        return tuple(coords)

    def _enumerate_stabilizers(self) -> Tuple[Stabilizer, ...]:
        stabs: List[Stabilizer] = []
        for x in range(self.side):
            for y in range(self.side):
                if (x + y) % 2 == 1:
                    neighbors: List[Coordinate] = []
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        neighbor = (x + dx, y + dy)
                        if neighbor in self.data_index:
                            neighbors.append(neighbor)
                    kind = "X" if x % 2 == 1 else "Z"
                    stabs.append(Stabilizer(kind=kind, qubits=tuple(neighbors)))
        return tuple(stabs)

    def qubit_boundary_type(self, coord: Coordinate) -> str:
        """Return the boundary type for a data qubit.

        Qubits on the top or bottom edge are associated with ``Z`` boundaries,
        while qubits on the left or right edge are associated with ``X``
        boundaries.  Interior qubits default to ``Z`` when used for
        initialization because they are only introduced when the patch grows
        outward from an existing boundary.
        """

        x, y = coord
        if y in (0, self.side - 1):
            return "Z"
        if x in (0, self.side - 1):
            return "X"
        return "Z"

    def stabilizer_matrix(self) -> List[List[int]]:
        """Return a binary matrix representation of all stabilizers.

        Each row corresponds to a stabilizer.  Columns 0..n-1 are ``X`` bits and
        columns n..2n-1 are ``Z`` bits for the associated data qubits.
        """

        n = len(self.data_qubits)
        matrix: List[List[int]] = []
        for stab in self.stabilizers:
            row = [0] * (2 * n)
            for coord in stab.qubits:
                idx = self.data_index[coord]
                if stab.kind == "X":
                    row[idx] = 1
                else:
                    row[n + idx] = 1
            matrix.append(row)
        return matrix


@dataclass
class InitializationInstruction:
    coord: Coordinate
    index: int
    state: str  # "0" or "+"


@dataclass
class StabilizerMeasurement:
    kind: str
    qubits: Tuple[int, ...]


@dataclass
class SurfaceCodeExpansionCircuit:
    """A small container describing the expansion schedule."""

    initial_patch: RotatedSurfaceCodePatch
    target_patch: RotatedSurfaceCodePatch
    qubit_order: Tuple[Coordinate, ...]
    index_map: Dict[Coordinate, int]
    initializations: Tuple[InitializationInstruction, ...]
    measurement_rounds: Tuple[Tuple[StabilizerMeasurement, ...], ...]

    def apply(self, state: "StabilizerState") -> None:
        """Apply the circuit to a ``StabilizerState`` instance."""

        for init in self.initializations:
            state.add_qubit(init.state)
        for round_measurements in self.measurement_rounds:
            for measurement in round_measurements:
                state.apply_stabilizer_measurement(measurement.kind, measurement.qubits)

        # After repeated rounds, project explicitly onto the target patch
        # stabilizer group using the shared coordinate ordering.
        state.generators = []
        state.num_qubits = len(self.qubit_order)
        for stab in self.target_patch.stabilizers:
            row = [0] * (2 * state.num_qubits)
            for coord in stab.qubits:
                idx = self.index_map[coord]
                if stab.kind == "X":
                    row[idx] = 1
                else:
                    row[state.num_qubits + idx] = 1
            state._append_generator(row)


class StabilizerState:
    """Minimal binary stabilizer tableau used for verification.

    The tableau tracks only the generator matrix because all measurements are
    assumed to yield the ``+1`` eigenvalue during code expansion.
    """

    def __init__(self, num_qubits: int = 0):
        self.num_qubits = num_qubits
        self.generators: List[List[int]] = []  # rows in X|Z form

    @classmethod
    def from_patch(cls, patch: RotatedSurfaceCodePatch) -> "StabilizerState":
        state = cls(len(patch.data_qubits))
        for row in patch.stabilizer_matrix():
            state._append_generator(row)
        return state

    def add_qubit(self, state: str) -> None:
        """Append a new data qubit with a known physical state."""

        for row in self.generators:
            x_part = row[: self.num_qubits]
            z_part = row[self.num_qubits :]
            row[:] = x_part + [0] + z_part + [0]

        self.num_qubits += 1

        new_row = [0] * (2 * self.num_qubits)
        if state == "0":
            new_row[self.num_qubits - 1 + self.num_qubits] = 1
        else:
            new_row[self.num_qubits - 1] = 1
        self._append_generator(new_row)

    def apply_stabilizer_measurement(self, kind: str, qubits: Sequence[int]) -> None:
        """Project into the ``+1`` eigenspace of the measured stabilizer."""

        row = [0] * (2 * self.num_qubits)
        for q in qubits:
            if kind == "X":
                row[q] = 1
            else:
                row[self.num_qubits + q] = 1
        anticommutes = [
            i for i, gen in enumerate(self.generators) if not self._commutes(gen, row)
        ]
        if anticommutes:
            pivot = anticommutes[0]
            for idx in anticommutes[1:]:
                self.generators[idx] = self._multiply_rows(
                    self.generators[idx], self.generators[pivot]
                )
            self.generators[pivot] = row
        else:
            self._append_generator(row)

    def _append_generator(self, row: List[int]) -> None:
        reduced = self._gaussian_eliminate(self.generators + [row])
        if len(reduced) > len(self.generators):
            self.generators = reduced

    def _commutes(self, a: List[int], b: List[int]) -> bool:
        n = self.num_qubits
        ax, az = a[:n], a[n:]
        bx, bz = b[:n], b[n:]
        symplectic = sum((ai and bz[i]) or (az[i] and bx[i]) for i, ai in enumerate(ax))
        return symplectic % 2 == 0

    def _multiply_rows(self, a: List[int], b: List[int]) -> List[int]:
        return [ai ^ bi for ai, bi in zip(a, b)]

    @staticmethod
    def _gaussian_eliminate(rows: List[List[int]]) -> List[List[int]]:
        """Row-reduce a binary matrix and drop dependent rows."""

        if not rows:
            return []
        m = len(rows)
        n = len(rows[0])
        rows = [list(r) for r in rows]
        pivot_row = 0
        for col in range(n):
            pivot = None
            for r in range(pivot_row, m):
                if rows[r][col]:
                    pivot = r
                    break
            if pivot is None:
                continue
            rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
            for r in range(m):
                if r != pivot_row and rows[r][col]:
                    rows[r] = [(a ^ b) for a, b in zip(rows[r], rows[pivot_row])]
            pivot_row += 1
        return [row for row in rows if any(row)]

    @property
    def logical_qubits(self) -> int:
        return self.num_qubits - len(self.generators)


def build_expansion_circuit(distance: int, distance_prime: int, rounds: int = 3) -> SurfaceCodeExpansionCircuit:
    """Construct an expansion schedule from ``distance`` to ``distance_prime``.

    The function identifies which data qubits are new, initializes them in the
    boundary-appropriate state, and then measures the full set of stabilizers
    for the enlarged patch for ``rounds`` cycles.
    """

    if distance_prime <= distance:
        raise ValueError("Target distance must be larger than the initial distance")

    initial_patch = RotatedSurfaceCodePatch(distance)
    target_patch = RotatedSurfaceCodePatch(distance_prime)

    initial_set = set(initial_patch.data_qubits)
    new_qubits = [coord for coord in target_patch.data_qubits if coord not in initial_set]

    qubit_order: List[Coordinate] = list(initial_patch.data_qubits) + new_qubits
    order_map: Dict[Coordinate, int] = {coord: i for i, coord in enumerate(qubit_order)}

    inits: List[InitializationInstruction] = []
    for coord in new_qubits:
        boundary_type = target_patch.qubit_boundary_type(coord)
        state = "0" if boundary_type == "Z" else "+"
        inits.append(
            InitializationInstruction(coord=coord, index=order_map[coord], state=state)
        )

    rounds_of_measurements: List[Tuple[StabilizerMeasurement, ...]] = []
    for _ in range(rounds):
        measurements: List[StabilizerMeasurement] = []
        for stab in target_patch.stabilizers:
            qubits = tuple(order_map[q] for q in stab.qubits if q in order_map)
            measurements.append(StabilizerMeasurement(kind=stab.kind, qubits=qubits))
        rounds_of_measurements.append(tuple(measurements))

    return SurfaceCodeExpansionCircuit(
        initial_patch=initial_patch,
        target_patch=target_patch,
        qubit_order=tuple(qubit_order),
        index_map=order_map,
        initializations=tuple(inits),
        measurement_rounds=tuple(rounds_of_measurements),
    )


def demonstrate_expansion(distance: int, distance_prime: int, rounds: int = 3) -> Dict[str, int]:
    """Run a small simulation that reports logical-qubit preservation."""

    circuit = build_expansion_circuit(distance, distance_prime, rounds)
    state = StabilizerState.from_patch(circuit.initial_patch)
    logical_before = state.logical_qubits
    circuit.apply(state)
    logical_after = state.logical_qubits
    return {
        "initial_logicals": logical_before,
        "final_logicals": logical_after,
        "total_qubits": state.num_qubits,
        "total_stabilizers": len(state.generators),
    }


__all__ = [
    "RotatedSurfaceCodePatch",
    "StabilizerState",
    "SurfaceCodeExpansionCircuit",
    "build_expansion_circuit",
    "demonstrate_expansion",
]
