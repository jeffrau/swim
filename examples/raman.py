"""Harmonic and perturbative Raman spectra of a polarized square ferromagnet."""
import numpy as np
import swim as sw


def square_model():
    cell = sw.unit_cell(a1=[1, 0, 0], a2=[0, 1, 0], sites=[[0, 0, 0]])
    model = sw.spin_model(cell, fields=[[0, 0, 1]], order=[[0, 0, 1]])
    # The xz torques cancel in the Hamiltonian and add in Rxx - Ryy.
    xz = np.array([[0, 0, .2], [0, 0, 0], [.2, 0, 0]])
    model.add_exchange(0, 0, [1, 0, 0], -np.eye(3) + xz)
    model.add_exchange(0, 0, [0, 1, 0], -np.eye(3) - xz)
    return model


def main():
    calc = sw.calculation(square_model(), spin=.5, grid=5, energy=(0, 2), bins=200, delta=.02)
    r = calc.harmonic_raman()
    crossed = r.project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
    difference = r.contract([1, -1, 0, 0, 0, 0])

    print(f"Crossed diagonals   {crossed.zeroth_moment:.4f} meV² per cell")
    print(f"Rxx - Ryy           {difference.zeroth_moment:.4f} meV² per cell")
    print(f"Crossed, 0 to 2 meV {crossed.total @ np.diff(r.edges):.6f} meV² per cell")
    np.testing.assert_allclose([crossed.zeroth_moment, difference.zeroth_moment], [.01, .04])
    np.testing.assert_allclose(crossed.total, crossed.one_magnon, atol=1.e-14)
    np.testing.assert_allclose(difference.total, 4 * crossed.total, atol=1.e-14)

    # The correction redistributes weight but preserves both moments here.
    p = calc.perturbative_raman().project(incoming=[1, 1, 0], outgoing=[1, -1, 0])
    print(f"Order S² density    {p.order_s2.min():.6f} to {p.order_s2.max():.6f} meV per cell")
    print(f"Corrected area      {p.zeroth_moment:.4f} meV² per cell")
    print(f"First moment        {p.first_moment:.4f} meV³ per cell")
    np.testing.assert_allclose(p.order_s3, crossed.one_magnon, atol=1.e-14)
    np.testing.assert_allclose([p.zeroth_moment, p.first_moment], [.01, .01])


if __name__ == "__main__":
    main()
