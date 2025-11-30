# surface-code-injection

This repository contains a lightweight Python helper for constructing and
simulating expansion circuits that grow a rotated surface code from distance
`d` to `d'` while preserving the encoded logical state.

## Usage

```bash
python - <<'PY'
from surface_code_expansion import build_expansion_circuit, demonstrate_expansion

# Build the circuit that grows a distance-2 patch to distance-3 and simulates
# three rounds of stabilizer measurements on the enlarged lattice.
circuit = build_expansion_circuit(2, 3, rounds=3)

# Verify that the expansion preserves the number of logical qubits.
print(demonstrate_expansion(2, 3, rounds=3))
PY
```

The `surface_code_expansion` module exposes:

- **`RotatedSurfaceCodePatch`** – generates the data-qubit layout and stabilizer
  generators for a rotated surface code at a given distance.
- **`build_expansion_circuit`** – identifies which qubits are added along the
  new boundaries (initializing them to `|0>` on `Z`-type edges and `|+>` on
  `X`-type edges) and assembles stabilizer-measurement rounds for the expanded
  code.
- **`demonstrate_expansion`** – runs the expansion through a minimal stabilizer
  tableau to confirm that the single logical qubit is preserved after the
  promotion from distance `d` to `d'`.
