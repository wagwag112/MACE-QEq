from pathlib import Path

import numpy as np
from ase.io import read, write


STRUCTURES = Path("/work/hoang0000/Li_Li6PS5Cl/structures")
SAMPLE_PATH = STRUCTURES / "md_frame2000.vasp"
PISTON_PATH = STRUCTURES / "Li_piston.vasp"
OUTPUT_PATH = STRUCTURES / "constP_latest.vasp"
VACUUM_EACH_SIDE = 10.0  # Ã…


def main():
    sample = read(SAMPLE_PATH)
    piston = read(PISTON_PATH)

    for label, atoms in (("sample", sample), ("piston", piston)):
        cell = atoms.cell.array
        if not np.allclose(cell, np.diag(cell.diagonal())) or np.any(cell.diagonal() <= 0):
            raise SystemExit(f"{label}: expected a positive diagonal cell")

    if set(piston.get_chemical_symbols()) != {"Li"}:
        raise SystemExit("Piston must contain only Li")

    piston.set_constraint()
    piston.positions[:, :2] *= sample.cell.lengths()[:2] / piston.cell.lengths()[:2]
    piston.positions[:, 2] -= piston.positions[:, 2].min()
    planes = np.unique(np.round(piston.positions[:, 2], 8))
    if len(planes) != 2:
        raise SystemExit(f"Expected two Li planes in piston, found {len(planes)}")

    thickness = np.ptp(piston.positions[:, 2])
    gap = thickness  # Use one piston plane spacing at each sample interface.
    z_low = sample.positions[:, 2].min()
    z_high = sample.positions[:, 2].max()
    bottom, upper = piston.copy(), piston.copy()
    bottom.positions[:, 2] += z_low - gap - thickness
    upper.positions[:, 2] += z_high + gap

    sample.set_constraint()
    combined = sample + bottom + upper
    combined.center(vacuum=VACUUM_EACH_SIDE, axis=2)

    try:
        with OUTPUT_PATH.open("x", encoding="utf-8") as handle:
            write(handle, combined, format="vasp", direct=True, sort=False)
    except FileExistsError:
        raise SystemExit(f"Output already exists: {OUTPUT_PATH}") from None

    z = combined.positions[:, 2]
    print(f"Saved {OUTPUT_PATH}")
    print(f"{len(sample)} + 2 x {len(piston)} = {len(combined)} atoms")
    print(f"Piston-sample gap along z: {gap:.4f} A each side")
    print(f"Vacuum bottom={z.min():.3f} A, upper={combined.cell[2, 2] - z.max():.3f} A")
    print(f"Cell lengths: {combined.cell.lengths().round(5)} A")


if __name__ == "__main__":
    main()
