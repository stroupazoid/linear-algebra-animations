"""
Nine-point square: nonlinear transformation and Jacobian.
Spyder: select Tools > Preferences > IPython console > Graphics >
Backend: Qt (or Automatic), restart the kernel, and run with F5.

Edit F and jacobian below together to explore other transformations.
Only NumPy and Matplotlib are required.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button


def F(P):
    """Apply F(x,y) = (x**2, x*y) to an array of points."""
    x, y = P[..., 0], P[..., 1]
    return np.stack((x**2, x*y), axis=-1)


def jacobian(x, y):
    """Jacobian of F at (x,y)."""
    return np.array([[2*x, 0], [y, x]], dtype=float)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.5))
    fig.subplots_adjust(left=.06, right=.97, top=.83,
                        bottom=.31, wspace=.30)
    fig.suptitle("Nine-point square: nonlinear map vs. Jacobian",
                 fontsize=17)

    # Nine sample points: four corners, four edge midpoints, center.
    g = np.array([-1., 0., 1.])
    X, Y = np.meshgrid(g, g)
    offsets = np.column_stack((X.ravel(), Y.ravel()))
    colors = plt.cm.tab10(np.arange(9))

    # Sample full grid lines too, so curvature is visible.
    t = np.linspace(-1, 1, 201)
    lines = []
    for k in g:
        lines.append(np.column_stack((t, np.full_like(t, k))))
        lines.append(np.column_stack((np.full_like(t, k), t)))

    def slider(y, label, low, high, initial, step):
        ax = fig.add_axes([.20, y, .59, .032])
        return Slider(ax, label, low, high, valinit=initial,
                      valstep=step)

    sx = slider(.22, "Center x", -2, 2, 1, .05)
    sy = slider(.17, "Center y", -2, 2, 1, .05)
    sh = slider(.12, "Half side", .025, 1.5, .5, .025)
    reset = Button(fig.add_axes([.83, .12, .10, .055]), "Reset")
    info = fig.text(.5, .045, "", ha="center", fontsize=10)

    def redraw(_=None):
        p = np.array([sx.val, sy.val])
        h = sh.val
        J = jacobian(*p)
        points = p + h*offsets

        def linear(P):
            # Affine approximation, anchored at F(p).
            # Row-vector storage requires J.T.
            return F(p) + (P-p) @ J.T

        transforms = (lambda P: P, F, linear)
        titles = ("Original square", "Exact F(x,y)",
                  "Jacobian approximation")
        all_bounds = []

        for ax, transform, title in zip(axes, transforms, titles):
            ax.clear()
            curves = [transform(p + h*line) for line in lines]
            Q = transform(points)
            for curve in curves:
                ax.plot(curve[:, 0], curve[:, 1],
                        color="0.45", lw=1.5, zorder=2)
            ax.scatter(Q[:, 0], Q[:, 1], c=colors,
                       s=55, edgecolors="black", linewidths=.5,
                       zorder=4)
            for i, q in enumerate(Q):
                ax.annotate(str(i+1), q, xytext=(5, 5),
                            textcoords="offset points", fontsize=9)
            ax.set_title(title)
            ax.set_xlabel("x" if ax is axes[0] else "u")
            ax.set_ylabel("y" if ax is axes[0] else "v")
            ax.grid(alpha=.22)
            ax.set_aspect("equal", adjustable="box")
            ax.axhline(0, color="0.7", lw=.7, zorder=0)
            ax.axvline(0, color="0.7", lw=.7, zorder=0)
            all_bounds.append(np.vstack([Q, *curves]))

        # Use identical scales and limits on the two output panels.
        # Include the exact image of the entire square boundary.
        def limits(ax, data):
            lo, hi = data.min(axis=0), data.max(axis=0)
            mid = (lo+hi)/2
            span = max(np.max(hi-lo), .05)
            r = .65*span
            ax.set_xlim(mid[0]-r, mid[0]+r)
            ax.set_ylim(mid[1]-r, mid[1]+r)

        limits(axes[0], all_bounds[0])
        both = np.vstack(all_bounds[1:])
        for ax in axes[1:]:
            limits(ax, both)

        det = np.linalg.det(J)
        area = (2*h)**2
        error = np.max(np.linalg.norm(F(points)-linear(points), axis=1))
        info.set_text(
            f"J = [[{J[0,0]:.3g}, {J[0,1]:.3g}], "
            f"[{J[1,0]:.3g}, {J[1,1]:.3g}]]    "
            f"det J = {det:.4g}    "
            f"Original area = {area:.4g}    "
            f"Linearized area = {abs(det)*area:.4g}\n"
            f"Maximum error at the nine points = {error:.4g} "
            "(overlapping points may share labels)"
        )
        fig.canvas.draw_idle()

    for s in (sx, sy, sh):
        s.on_changed(redraw)

    def reset_all(_):
        for s in (sx, sy, sh):
            s.reset()

    reset.on_clicked(reset_all)
    # Retain widget references for nonblocking GUI backends (Spyder).
    fig._square_widgets = (sx, sy, sh, reset)
    redraw()
    plt.show()
    return fig


if __name__ == "__main__":
    main()
