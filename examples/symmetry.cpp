// Ising exchange on 16d. This example links only to swim::symmetry.
#include <swim/symmetry.hpp>
#include <iostream>

namespace sy = swim::symmetry;

int main() {
    sy::crystal c(3, 227);
    sy::seed s{"d"};
    s.doublet = "Eg";
    c.set_orbits({s});

    sy::hamiltonian h{3, c.vectors};
    const auto local = sy::spin_basis::local;
    const auto g = c.moment(0, local).coefficients({{"zz", 6.}});
    h.frames = c.moments({g}, local);
    h.declared = c.operations;
    for (const auto &site : c.sites) {
        h.positions.push_back(site.position);
        h.time.push_back(site.time);
        h.order.push_back(site.axes.row(2).transpose());
    }

    const auto bonds = c.exchange({0, 1, {0, 0, 0}}, local, sy::tensor_form::spherical);
    const auto values = bonds.basis.coefficients({{"zz", -.10}});
    const auto tensors = bonds.evaluate(values);
    for (std::size_t i = 0; i < bonds.members.size(); ++i)
        h.add_exchange(bonds.members[i].link, tensors[i]);

    const auto orbit = sy::detect(h);
    // Only local z is visible. Specify the doublet on one input site.
    sy::doublet_search options;
    options.sites[0] = "Eg";
    auto fit = sy::recover_doublets(h, options);
    auto domains = fit.detect(h);
    std::cout << "Recovered " << fit.parent.orbits[0].doublet << ", "
              << domains.representatives.size() << " orientations\n";
    std::cout << h.positions.size() << " sites, " << h.exchanges.size()
              << " directed bonds, " << orbit.operations.size() << " operations, "
              << orbit.representatives.size() << " orientations\n";
}
