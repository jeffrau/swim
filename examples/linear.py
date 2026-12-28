"""Compare linear and nonlinear spin waves in an easy-axis antiferromagnet."""
import numpy as np

import swim as sw


def main():
    cell = sw.unit_cell(a1=[1, 0, 0], sites=[[0, 0, 0], [0.5, 0, 0]])
    model = sw.spin_model(cell, order=[[0, 0, 1], [0, 0, -1]])
    for bond in cell.neighbours():
        model.add_exchange(bond, np.diag([1.0, 1.0, 1.5]))

    q = sw.point((0.25, 0, 0))
    print("Approximation    Magnon energy    LL weight from 4 to 7 (spin² per two-site cell)")
    for linear in (True, False):
        calc = sw.calculation(
            model, spin=1, grid=32, kbt=0.3, linear=linear,
            energy=(-1, 8), bins=450, delta=0.02, threads=2,
        )
        modes = calc.quasiparticles(q)
        cut = calc.run(q)
        weight = cut.intensity("ll").integrate(4, 7).values.item()
        name = "linear" if linear else "nonlinear"
        print(f"{name:<16} {modes.energies[0]:13.6f}    {weight:.6f}")


if __name__ == "__main__":
    main()
