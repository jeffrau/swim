"""Thermal gap of the square-lattice Heisenberg-compass ferromagnet.

Reproduce the L = 40 column of Fig. S2 of arXiv:2301.11948v2.
Energies and k_B T are in units of J, with K/J = 5 and unit spins.
"""
import numpy as np
import swim as sw


def compass_model(j=1., k=5.):
    square = sw.layer_group(61)
    square.add_orbit("a")
    # A quarter turn takes the x bond into the y bond.
    square.add_exchange(0, 0, [1, 0, 0], tensor=np.diag([-j-k, -j, -j]))
    return square.model(order=[[1, 0, 0]])


def main():
    model = compass_model()
    print("k_B T/J    gap/J       <S_x>")
    for t in (.008, .016, .024, .032, .040):
        # initial_shift stabilizes the first solve. Anderson then updates the correction.
        calc = sw.calculation(
            model, spin=1., grid=40, statistics="classical", kbt=t,
            self_consistent="quartic", solver=dict(initial_shift=.1, quartic_tol=1.e-12),
            threads=2, use_gpu=False,
        )
        gap = calc.quasiparticles([0, 0, 0]).energies[0]
        moment = calc.site_averages().longitudinal[0]
        print(f"{t:.3f}      {gap:.8f}  {moment:.8f}")


if __name__ == "__main__":
    main()
