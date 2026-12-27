"""Harmonic transport for a kagome ferromagnet with out-of-plane DM exchange."""
import numpy as np

import vertex as sw


def kagome(dm=.15):
    cell = sw.unit_cell(a1=[2., 0., 0.], a2=[1., np.sqrt(3), 0.],
                        sites=[[0.,0.,0.], [1.,0.,0.], [.5,np.sqrt(3)/2,0.]])
    model = sw.spin_model(cell, fields=[[0.,0.,.3]]*3, order=[[0.,0.,1.]]*3)
    for bond in cell.neighbours(1):
        # The arrows 0 -> 1 -> 2 -> 0 circulate around both triangles.
        d = dm if (bond.j - bond.i) % 3 == 1 else -dm
        model.add_exchange(bond, [[-1., d, 0.], [-d, -1., 0.], [0., 0., -1.]])
    return model


if __name__ == "__main__":
    calc = sw.calculation(kagome(), spin=.5, grid=48, temperature=.4)
    print("Energy terms per cell (meV)", calc.thermodynamics())
    print("Chern numbers", [calc.chern_number(i) for i in range(3)])
    print("Band contributions (W/K)", calc.thermal_hall_spectrum(si=True)[...,2].sum(axis=(0,1)))
    for method in ("velocity", "plaquette"):
        print(method, "kappa_xy per layer (W/K)", calc.thermal_hall(si=True, method=method)[2])
