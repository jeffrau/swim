"""Experimental options."""

vertex_product = "vertex_product"
mori = "mori"
mori_angular = "mori_angular"


def _resolve(mode, vertex, linear, corrections, statistics, reference, refine):
    if not isinstance(mode, str) or mode not in ("dyson", vertex_product, mori, mori_angular):
        raise ValueError("Use resummation='dyson', 'vertex_product', 'mori' or 'mori_angular'")
    if mode in (mori, mori_angular):
        if linear or statistics != "quantum" or vertex or refine:
            raise ValueError("Experimental Mori requires nonlinear quantum spin waves "
                             "without vertex_product or refine_green")
        if reference and corrections != "one_loop":
            raise ValueError("Experimental Mori on a quartic reference requires corrections='one_loop'")
        return mode
    if vertex or mode == vertex_product:
        if linear:
            raise ValueError("vertex_product requires nonlinear spin waves")
        return vertex_product
    return "dyson"
