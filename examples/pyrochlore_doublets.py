"""Nearest-neighbour Ising exchange for a non-Kramers doublet on 16d."""
import numpy as np
import swim as sw


def ising(jzz=-.10, gz=6.):
    c = sw.space_group(227, a=1.)
    c.add_orbit("d", doublet="Eg", spin_basis="local", g={"zz": gz})
    c.add_exchange(0, 1, spin_basis="local", form="spherical",
                   coefficients={"zz": jzz})
    z = np.array([site.axes[2] for site in c.sites])
    return c, z


def main():
    site = sw.symmetry.catalogue(227).position("d")
    for d in site.doublets:
        print(d.key, d.parity.astype(int))

    c, order = ising()
    orbit = c.domain_orbit(order=order)
    print("Spatial orientations", len(orbit.representatives))

    model = c.model(order=order)
    calc = sw.calculation(model, spin=.5, grid=4)
    print("Energies at Γ (meV)", calc.quasiparticles([0, 0, 0]).energies)

    # Couple a non-Kramers site to a dipolar–octupolar site.
    mixed = sw.space_group(227)
    a = mixed.add_orbit("d", doublet="Eg")[0]
    b = mixed.add_orbit("c", doublet="G5g+G6g")[0]
    basis = mixed.bond(a, b, spin_basis="local", form="cartesian").basis
    for name, tensor in zip(basis.labels, basis.tensors):
        local = mixed.sites[a].axes @ tensor @ mixed.sites[b].axes.T
        print(name, "\n", local.round(5) + 0.)


if __name__ == "__main__":
    main()
