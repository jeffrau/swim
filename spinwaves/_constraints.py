"""Readable tensor constraints, derived on demand from the native tensor basis."""
import numpy as np


def _parameters(columns):
    """Express each real entry in terms of well-resolved independent entries."""
    n = columns.shape[1]
    if not n:
        return [], columns
    q = np.linalg.qr(columns)[0]
    residual = q.copy()
    pivots = []
    for _ in range(n):
        # Prefer the first entry in reading order, avoiding nearly zero pivots
        # in rotated frames. Work with an orthonormal basis, independent of
        # the normalization or order of the native parameters.
        norm = np.linalg.norm(residual, axis=1)
        i = int(np.argmax(norm >= .5*norm.max()))
        direction = residual[i]/norm[i]
        residual -= np.outer(residual @ direction, direction)
        pivots.append(i)
    pivots.sort()
    weights = np.linalg.solve(q[pivots].T, q.T).T
    rounded = np.rint(weights)
    return pivots, np.where(abs(weights-rounded) < 1.e-12, rounded, weights)


def _expression(row, labels):
    terms = []
    for x, label in zip(row, labels):
        if x:
            factor = "" if abs(x) == 1 else f"{abs(x):.10g}*"
            terms.append(("-" if x < 0 else "+") + factor + label)
    return "".join(terms).lstrip("+") or "0"


class _inspection:
    def __init__(self, native, axes, spherical, local):
        self._native = native
        self._axes = axes
        self._spherical = spherical
        self._local = local

    def __getattr__(self, key):
        return getattr(self._native, key)

    def _constraints(self):
        columns = []
        for matrix in self._tensors():
            if self._axes is not None:
                left, right = self._axes
                matrix = left @ matrix @ right.T
            if self._spherical:
                z = self._spherical(matrix)
                matrix = np.stack([z.real, z.imag], axis=-1)
            columns.append(matrix.ravel())
        return _parameters(np.asarray(columns).reshape(len(columns), 18 if self._spherical else 9).T)

    def _display(self, weights):
        labels = "ABCDEFGHI"
        entries = [_expression(row, labels) for row in weights]
        axes = "local" if self._local else "solver"
        if self._spherical:
            axes += ", spherical rows (+,-,z), columns (-,+,z)"
            def combine(re, im):
                if im == "0":
                    return re
                term = "i*(" + im + ")"
                return term if re == "0" else re + "+" + term
            entries = [combine(re, im) for re, im in zip(entries[::2], entries[1::2])]
        width = [max(map(len, entries[k::3])) for k in range(3)]
        rows = ["[" + " ".join(x.rjust(w) for x,w in zip(entries[i:i+3],width)) + "]"
                for i in (0, 3, 6)]
        n = weights.shape[1]
        return "\n".join([f"{self._title} ({axes})", "Allowed " + self._kind, *rows,
                          f"{n} independent real parameter{'s' if n != 1 else ''}" + self._count])

    def __repr__(self):
        return self._display(self._constraints()[1])

    def violation(self, tensor):
        pivots, weights = self._constraints()
        if self._spherical:
            names = [f"{part}({self._symbol}{x}{y})" for x in "+-z" for y in "-+z" for part in ("Re","Im")]
            entries = np.stack([tensor.real, tensor.imag], axis=-1).ravel()
        else:
            names = [f"{self._symbol}{x}{y}" for x in "xyz" for y in "xyz"]
            entries = tensor.ravel()
        # Use the supplied components for diagnostics. Validation itself uses
        # the full-precision projection in solver axes, never this display.
        expected = weights @ entries[pivots]
        i = int(np.argmax(abs(entries-expected)))
        relation = _expression(weights[i], [names[j] for j in pivots])
        involved = [j for j,w in zip(pivots,weights[i]) if w] + [i]
        given = ", ".join(f"{names[j]} = {entries[j]:.14g}" for j in involved)
        simple = len(involved) == 2 and np.max(abs(weights[i])) == 1
        rule = f"{names[i]} = {relation}"
        if simple and relation == names[involved[0]]:
            rule = f"{relation} = {names[i]}"
        return ValueError(f"{self._error}.\n"
                          f"{self._display(weights)}\nRequired {rule}\nGiven {given}\n"
                          f"Discrepancy in {names[i]} = {entries[i]-expected[i]:.8g}. "
                          + self._unchanged)


class bond(_inspection):
    """A directed reference exchange and its symmetry images."""
    _kind = "exchange"
    _symbol = "J"
    _error = "Exchange tensor violates the symmetry of this bond"
    _unchanged = "No exchanges added."

    @property
    def _title(self):
        link = self.members[0].link
        return f"Bond {link.i} -> {link.j}, shift {link.shift.tolist()}"

    @property
    def _count(self):
        n = len(self.members)
        return f", {n} equivalent bond{'s' if n != 1 else ''}"

    def _tensors(self):
        return self.basis.tensors

    def allowed_exchange(self):
        """Return the allowed matrix in input axes. Letters are independent real entries."""
        return repr(self)


class moment(_inspection):
    """Allowed moment tensors on a site, with native projection and evaluation."""
    _kind = "g"
    _symbol = "g"
    _error = "Moment tensor violates the symmetry of this site"
    _unchanged = "No orbit added."
    _count = ""

    def __init__(self, native, axes, spherical, local, title):
        super().__init__(native, axes, spherical, local)
        self._title = title

    def _tensors(self):
        return self.tensors

    def allowed_g(self):
        """Return the allowed g matrix in input axes."""
        return repr(self)
