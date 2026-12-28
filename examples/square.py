"""A square-lattice ferromagnet specified entirely by arrays."""
import numpy as np
import swim as sw


def main():
    cell = sw.unit_cell(
        a1=[1, 0, 0],
        a2=[0, 1, 0],
        sites=[[0, 0, 0]],
        angstrom_per_unit=3.,
    )
    model = sw.spin_model(cell, fields=[[0, 0, .5]])
    for bond in cell.neighbours(1):
        model.add_exchange(bond, -1.)
    order = np.array([[0, 0, 1]])
    calc = sw.calculation(model, order=order, grid=(16, 8), energy=(0, 6), bins=256, delta=.025)
    line = sw.path([(0, 0, 0), (.5, 0, 0), (.5, .5, 0), (0, 0, 0)],
                   labels=["Γ", "X", "M", "Γ"])
    cut = calc.run(line)
    print(cut.summary())
    print(cut.reference_energies().values[:, 0])

    # At Γ the Bragg peak adds 128 S² to the connected neutron weight.
    static = calc.static_structure_factor(line)
    print("Equal-time weight including Bragg (spin² per cell)", static.intensity())
    np.testing.assert_allclose(static.intensity("connected"), .25)
    np.testing.assert_allclose(static.bragg[0, 2, 2], 32.)


if __name__ == "__main__":
    main()
