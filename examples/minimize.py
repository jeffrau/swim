"""Follow a two-site antiferromagnet through a field scan without a momentum grid."""
import numpy as np
import swim as sw


def main():
    cell = sw.unit_cell(
        a1=[1, 0, 0],
        sites=[[0, 0, 0], [.5, 0, 0]],
    )
    model = sw.spin_model(cell)
    for bond in cell.neighbours():
        model.add_exchange(bond, 1.)

    # Use the previous solution as the starting point for each field.
    order = np.array([[1., 0, 0], [-1., 0, 0]])
    print("field     energy/cell    mean z    max torque")
    for field in (.25, .5, .75, 1.):
        model.fields = np.tile([0, 0, field], (2, 1))
        result = model.minimize(order, spin=.5, full_output=True)
        if result.unstable:
            raise RuntimeError(f"Unresolved instability in the two-site cell at field {field}")
        if not result.converged:
            raise RuntimeError(f"Unconverged order at field {field}, residual {result.residual}")
        order = result.order
        print(f"{field:5.2f}    {result.energy:12.8f}    {order[:, 2].mean():6.3f}    {result.max_torque:.2e}")


if __name__ == "__main__":
    main()
