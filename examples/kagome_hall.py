"""Harmonic transport for a kagome ferromagnet with out-of-plane DM exchange."""
import numpy as np

import swim as sw


def kagome(dm=.15):
    layer = sw.layer_group(80, a=2., acute=True, origin=(.5, .5, 0))
    layer.add_orbit("d")
    # The 2 → 1 bond points along +x. Positive Dz circulates 2 → 1 → 0 → 2.
    layer.add_exchange(2, 1, coefficients={"J": -1., "Dz": dm})
    return layer.model(fields=[[0, 0, .3]]*3, order=[[0, 0, 1]]*3,
                       hkl_basis=2*np.pi*np.linalg.inv(layer.vectors).T)


if __name__ == "__main__":
    calc = sw.calculation(kagome(), spin=.5, grid=48, kbt=.4)
    print("Energy terms per cell (meV)", calc.thermodynamics())
    print("Chern numbers", [calc.chern_number(i) for i in range(3)])
    print("Band contributions (W/K)", calc.thermal_hall_spectrum(si=True)[...,2].sum(axis=(0,1)))
    for method in ("velocity", "plaquette"):
        print(method, "kappa_xy per layer (W/K)", calc.thermal_hall(si=True, method=method)[2])
