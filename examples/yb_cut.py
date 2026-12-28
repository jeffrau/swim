"""Run from the repository root with python3 -m examples.yb_cut."""
from pathlib import Path

import numpy as np
import swim as sw


# Keep the site and bond order of the reference data for direct comparisons.
# Notebook 05 builds the same Hamiltonian from one local matrix on 16d.
# Four local spin frames in cubic Cartesian coordinates.
signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
z = signs / np.sqrt(3)
x = signs * [-2, 1, 1] / np.sqrt(6)
y = np.cross(z, x)
axes = np.stack((x, y, z), axis=-1)
cell = sw.unit_cell(
    a1=[0, .5, .5],
    a2=[.5, 0, .5],
    a3=[.5, .5, 0],
    sites=signs / 8,
    frames=axes @ np.diag([4.17, 4.17, 2.14]),
    angstrom_per_unit=10.026,
)
model = sw.spin_model(cell, fields=np.zeros((4, 3)))

# Thompson exchanges in meV, in the local spin axes above.
jzz, jpm, jpp, jpz = .026, .074, .048, -.159
w = np.exp(2j * np.pi / 3)
gamma = np.array([[0, 1, w, w.conjugate()],
                  [1, 0, w.conjugate(), w],
                  [w, w.conjugate(), 0, 1],
                  [w.conjugate(), w, 1, 0]])

for bond in sw.neighbours(cell, 1):
    i, j = bond.i, bond.j
    p = jpp * gamma[i, j]
    t = -jpz * gamma[i, j].conjugate()
    exchange = np.array([[2*(-jpm+p.real), -2*p.imag, 2*t.real],
                         [-2*p.imag, 2*(-jpm-p.real), -2*t.imag],
                         [2*t.real, -2*t.imag, jzz]])
    model.add_exchange(bond, exchange)

# Seed the [001] domain by expressing the global z direction in local axes.
# The minimizer is free to rotate all four spins independently.
order = model.minimize(axes[:, 2, :], spin=.5, tol=2e-16)


def main(out):
    calc = sw.calculation(model, grid=32, spin=.5, order=order, threads=8,
                          energy=(0, 1.25), bins=1024, delta=.001)
    path = sw.path([(0, 0, 0), (2, -2, 0), (2, 0, 0), (0, 0, 0)])
    job = calc.plan(path)
    print(job.summary())
    cut = job.run(save=out / "yb.h5")
    print(cut.summary())
    # From here on, only the result file is needed.
    cut = sw.load(out / "yb.h5")
    p = (0, 0, 1)
    tensor = cut.tensor("tt", row=11)
    print("tt at row 11", tensor.shape)
    assert np.allclose(cut.sf(p).values + cut.nsf(p).values, cut.intensity().values)

    import matplotlib.pyplot as plt

    with plt.style.context(Path(__file__).resolve().parents[1] / "notebooks" / "default.mplstyle"):
        cmap = plt.get_cmap().with_extremes(under="0.65")
        fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.5), sharex=True, layout="constrained")
        views = (cut.intensity(), cut.sf(p), cut.nsf(p))
        names = ("Unpolarized", "Spin flip, averaged over incident signs", "Non-spin flip")
        limit = np.percentile(views[0].image(.02).data.compressed(), 98)
        for ax, data, name in zip(axes, views, names):
            # Use image.data and image.x_edges directly, or let image.plot do it.
            image = data.image(energy_sigma=.02)
            image.plot(ax, cmap=cmap, vmin=-1e-10, vmax=limit)
            ax.set(title=name, xlabel="", ylabel="Energy (meV)")
            ax.title.set_fontsize(11)
            ax.tick_params(labelsize=10)
        axes[-1].set_xlabel("Momentum (cubic r.l.u.)")
        fig.suptitle("Thompson model at zero field   /   spin axis [001]", fontsize=14)
        fig.colorbar(axes[0].collections[0], ax=axes, pad=.02,
                     label=r"Intensity ($\mu_{\mathrm{B}}^2$/meV per four-Yb cell)")
        fig.savefig(out / "yb.png")
        plt.close(fig)


if __name__ == "__main__":
    main(Path("build/measurements"))
