"""Exact and sampled transverse averages for a Yb₂Ti₂O₇ cut."""
from pathlib import Path

import numpy as np
import swim as sw


def compare(preview, exact, destination):
    import matplotlib.pyplot as plt

    # Restore s = (h + k)/2 on the horizontal axis, keeping the half cells.
    s = 3 * exact.x_edges / exact.x_edges[-1] - 1.5
    difference = preview.data - exact.data
    limit = np.percentile(exact.data.compressed(), 99)
    error = np.percentile(abs(difference.compressed()), 99)
    with plt.style.context(Path(__file__).resolve().parents[1] / "notebooks" / "default.mplstyle"):
        intensity = plt.get_cmap().with_extremes(under="0.65")
        fig, axes = plt.subplots(3, 1, figsize=(6.8, 8), sharex=True, layout="constrained")
        panels = [
            ("Full window average", exact.data, intensity, -1e-10, limit),
            ("Six samples per slice", preview.data, intensity, -1e-10, limit),
            ("Sampled minus full", difference, "turbo", -error, error),
        ]
        for ax, (name, data, cmap, lo, hi) in zip(axes, panels):
            mesh = ax.pcolormesh(s, exact.y_edges, data, cmap=cmap, vmin=lo, vmax=hi)
            ax.set_title(name, fontsize=12)
            ax.set_ylabel("Energy (meV)")
            ax.tick_params(labelsize=10)
            fig.colorbar(mesh, ax=ax, pad=.02, label=r"$\mu_{\mathrm{B}}^2$/meV per cell")
        axes[-1].set_xlabel("s along (s − 1, s + 1, 0) in cubic r.l.u.")
        fig.savefig(destination)
        plt.close(fig)


def main(out, model, order):
    calc = sw.calculation(model, order=order,
                          grid=16, energy=(0, 1.25), bins=512, delta=.005)
    line = sw.path([(-2.5, -.5, 0), (.5, 2.5, 0)], count=49)
    # Half widths in cubic r.l.u., relative to every point along the path.
    window = sw.box(((-1, 1, 0), .2), ((0, 0, 1), .2))
    kwargs = dict(momentum_window=window, form_factor="yb3+", instrument=sw.direct(ei=2.5))
    jobs = {"preview": calc.plan(line, momentum_sampling=sw.sample(6, seed=57), **kwargs),
            "exact": calc.plan(line, **kwargs)}
    for name, job in jobs.items():
        print(name, job.summary())
    results = sw.queue(jobs, out=out)
    for name, cut in results.items():
        print(name, cut.summary())
    maps = [results[k].image(energy_sigma=.023) for k in ("preview", "exact")]
    compare(*maps, out / "window.png")
    preview, exact = [m.data for m in maps]
    valid = ~(np.ma.getmaskarray(preview) | np.ma.getmaskarray(exact))
    error = np.linalg.norm((preview-exact)[valid]) / np.linalg.norm(exact[valid])
    print(f"Relative L2 error on jointly covered bins: {error:.2%}")
    print("Covered bins absent from the preview:", np.count_nonzero(~exact.mask & preview.mask))


if __name__ == "__main__":
    from .yb_cut import model, order
    main(Path("build/measurements/window"), model, order)
