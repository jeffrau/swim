"""Check a honeycomb exchange matrix in cubic spin axes. Energies are in meV."""
import numpy as np
import swim as sw


def honeycomb(j=-4.75, k=-7.567, gamma=4.276, gamma_prime=2.362, j3=3.4):
    # Columns give the cubic spin axes in the laboratory frame.
    axes = np.array([[1, -1, 0], [1, 1, -2], [1, 1, 1]]) / np.sqrt([[2], [6], [3]])
    layer = sw.layer_group(72, a=np.sqrt(3), spin_axes=axes)
    layer.add_orbit("c")

    # The z bond runs from site 0 to site 1 one cell along a2.
    exchange = [[j, gamma, gamma_prime],
                [gamma, j, gamma_prime],
                [gamma_prime, gamma_prime, j+k]]
    layer.add_exchange(0, 1, [0, 1, 0], tensor=exchange)
    layer.add_exchange(0, 1, [-1, -1, 0], coefficients={"J": j3})
    return layer


if __name__ == "__main__":
    layer = honeycomb()
    cell = layer.unit_cell()
    for b in cell.neighbours(1):
        print(b.i, b.j, b.shift, cell.delta(b).round(4))
    print(layer.bond(0, 1, [0, 1, 0]))
    print(len(layer.model().exchanges), "directed exchanges")
