"""
Utilities for constructing rotated surface code memory experiments using stim.

This module extends the original square-patch builder to support rectangular
rotated surface codes with two independent distances:

    * d_x: the code distance along the X-boundary (smooth) direction.
    * d_z: the code distance along the Z-boundary (rough) direction.

The rectangle has two smooth (X) boundaries of length ``d_x`` along the top and
bottom edges and two rough (Z) boundaries of length ``d_z`` along the left and
right edges.  Setting ``d_x == d_z`` recovers the standard square rotated
surface-code layout.

The main entry point is :func:`build_rotated_surface_code_rectangular`, which
returns a :class:`stim.Circuit` implementing a memory experiment with the given
shape and optional noise parameters.  A backward-compatible wrapper
:func:`build_rotated_surface_code` is provided for the square case.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import stim


Coord = Tuple[int, int]


@dataclass(frozen=True)
class Stabilizer:
    """Description of a single stabilizer measurement qubit.

    Attributes:
        index: Integer index of the ancilla qubit in the stim circuit.
        coord: 2D coordinate used for ``QUBIT_COORDS`` annotations.
        kind: Either ``"X"`` for an X-type stabilizer or ``"Z"`` for a Z-type
            stabilizer.
        data_neighbors: Indices of the data qubits touched by this stabilizer
            (ordered clockwise starting from +x).  The order is chosen to match
            the standard rotated-surface-code entangling schedule.
    """

    index: int
    coord: Coord
    kind: str
    data_neighbors: Tuple[int, ...]


@dataclass(frozen=True)
class Layout:
    """Complete qubit layout for a rectangular rotated surface code."""

    data_qubits: Dict[Coord, int]
    stabilizers: List[Stabilizer]


# ---------------------------------------------------------------------------
# Layout construction
# ---------------------------------------------------------------------------


def _in_bounds(x: int, y: int, width: int, height: int) -> bool:
    return 0 <= x < width and 0 <= y < height


def _build_layout(d_x: int, d_z: int) -> Layout:
    """Builds qubit coordinates for a rectangular rotated surface code.

    Data qubits live on a checkerboard of even-parity coordinates inside an
    ``(2 * d_x - 1)`` by ``(2 * d_z - 1)`` rectangle.  Stabilizer ancilla
    qubits live on odd-parity coordinates inside the rectangle; their checker-
    board colour determines whether they are X- or Z-type.  The top/bottom
    boundaries are smooth (X) with length ``d_x`` and the left/right boundaries
    are rough (Z) with length ``d_z``.
    """

    width = 2 * d_x - 1
    height = 2 * d_z - 1

    data_qubits: Dict[Coord, int] = {}
    stabilizers: List[Stabilizer] = []

    # Assign data qubit indices on even parity coordinates.
    next_index = 0
    for y in range(height):
        for x in range(width):
            if (x + y) % 2 == 0:
                data_qubits[(x, y)] = next_index
                next_index += 1

    # Assign stabilizer ancilla indices on odd coordinates away from the edge.
    for y in range(1, height, 2):
        for x in range(1, width, 2):
            # Checkerboard colouring determines X vs Z.
            kind = "X" if (x + y) % 4 == 0 else "Z"

            neighbors: List[int] = []
            for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                nx, ny = x + dx, y + dy
                if not _in_bounds(nx, ny, width, height):
                    continue
                if (nx + ny) % 2 == 0:
                    neighbors.append(data_qubits[(nx, ny)])

            stabilizers.append(
                Stabilizer(
                    index=next_index,
                    coord=(x, y),
                    kind=kind,
                    data_neighbors=tuple(neighbors),
                )
            )
            next_index += 1

    return Layout(data_qubits=data_qubits, stabilizers=stabilizers)


# ---------------------------------------------------------------------------
# Noise helpers
# ---------------------------------------------------------------------------


def _maybe_append_noise(
    circuit: stim.Circuit, op: str, targets: Sequence[int], probability: float
) -> None:
    if probability and probability > 0:
        circuit.append(op, targets, probability)


# ---------------------------------------------------------------------------
# Circuit construction
# ---------------------------------------------------------------------------


def _entangle_stabilizers(
    circuit: stim.Circuit,
    layout: Layout,
    after_clifford_depolarization: float,
) -> None:
    """Adds entangling gates for one round of stabilizer measurements."""

    x_ancillas = [stab.index for stab in layout.stabilizers if stab.kind == "X"]
    z_ancillas = [stab.index for stab in layout.stabilizers if stab.kind == "Z"]

    # Prepare X ancillas in |+> by applying H after reset.
    if x_ancillas:
        circuit.append("H", x_ancillas)
        _maybe_append_noise(
            circuit, "DEPOLARIZE1", x_ancillas, after_clifford_depolarization
        )

    # Z-stabilizer CNOTs use data as control; X-stabilizer CNOTs use ancilla as control.
    for stab in layout.stabilizers:
        for data in stab.data_neighbors:
            if stab.kind == "Z":
                circuit.append("CX", [data, stab.index])
            else:
                circuit.append("CX", [stab.index, data])
            _maybe_append_noise(
                circuit,
                "DEPOLARIZE2",
                [data, stab.index],
                after_clifford_depolarization,
            )

    # Rotate X ancillas back for X-basis measurement.
    if x_ancillas:
        circuit.append("H", x_ancillas)
        _maybe_append_noise(
            circuit, "DEPOLARIZE1", x_ancillas, after_clifford_depolarization
        )


def build_rotated_surface_code_rectangular(
    d_x: int,
    d_z: int,
    rounds: int,
    *,
    after_clifford_depolarization: float = 0.0,
    before_round_data_depolarization: float = 0.0,
    after_reset_flip_probability: float = 0.0,
    before_measure_flip_probability: float = 0.0,
) -> stim.Circuit:
    """Construct a memory experiment for a rectangular rotated surface code.

    Args:
        d_x: Code distance along the smooth (X) boundaries.  This sets the
            horizontal span of the patch; the top and bottom boundaries each
            contain ``d_x`` data qubits.
        d_z: Code distance along the rough (Z) boundaries.  This sets the
            vertical span of the patch; the left and right boundaries each
            contain ``d_z`` data qubits.
        rounds: Number of syndrome-measurement rounds to perform.
        after_clifford_depolarization: Probability of depolarizing noise
            inserted after each Clifford operation.
        before_round_data_depolarization: Depolarizing noise applied to all
            data qubits at the start of each round.
        after_reset_flip_probability: Probability of a classical bit-flip error
            applied immediately after resetting ancilla qubits.
        before_measure_flip_probability: Probability of a classical bit-flip
            occurring immediately before ancilla measurements.

    Returns:
        A :class:`stim.Circuit` implementing the requested experiment.
    """

    if d_x < 2 or d_z < 2:
        raise ValueError("Code distances must be >= 2.")
    if rounds < 1:
        raise ValueError("Number of rounds must be >= 1.")

    layout = _build_layout(d_x, d_z)
    circuit = stim.Circuit()

    # Annotate qubit coordinates.
    for coord, index in layout.data_qubits.items():
        circuit.append("QUBIT_COORDS", [index], coord)
    for stab in layout.stabilizers:
        circuit.append("QUBIT_COORDS", [stab.index], stab.coord)

    data_indices = list(layout.data_qubits.values())
    ancilla_indices = [stab.index for stab in layout.stabilizers]

    # Initialise data qubits in |0> state.
    circuit.append("R", data_indices)

    for round_index in range(rounds):
        # Optional depolarizing noise on data qubits before each round.
        _maybe_append_noise(
            circuit,
            "DEPOLARIZE1",
            data_indices,
            before_round_data_depolarization,
        )

        # Reset ancillas to |0>.
        circuit.append("R", ancilla_indices)
        _maybe_append_noise(
            circuit, "X_ERROR", ancilla_indices, after_reset_flip_probability
        )

        # Entangling sequence for this round.
        _entangle_stabilizers(
            circuit, layout, after_clifford_depolarization=after_clifford_depolarization
        )

        # Pre-measurement classical flip noise.
        _maybe_append_noise(
            circuit, "X_ERROR", ancilla_indices, before_measure_flip_probability
        )

        # Measure ancillas.
        circuit.append("M", ancilla_indices)

    # Final measurement of data qubits in Z basis to close the memory.
    circuit.append("M", data_indices)

    return circuit


def build_rotated_surface_code(
    d: int,
    rounds: int,
    **noise_params,
) -> stim.Circuit:
    """Backward-compatible square rotated-surface-code builder.

    This function behaves like the original square builder by delegating to
    :func:`build_rotated_surface_code_rectangular` with ``d_x == d_z == d``.
    """

    return build_rotated_surface_code_rectangular(
        d_x=d, d_z=d, rounds=rounds, **noise_params
    )


__all__ = [
    "build_rotated_surface_code_rectangular",
    "build_rotated_surface_code",
]
