from fractions import Fraction as Q

from flint import arb, ctx
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, Polygon

ctx.prec = 40
TARGET = Q(79, 20)    # Stronger than the required bound 4.
CUT = Q(2, 5)           # Exactly 0.4.
MAX_DEPTH = 32
TAUS = (-1, 1)

ROOTS = [
    (CUT, Q(1), Q(0), Q(1)),
    (Q(0), CUT, CUT, Q(1)),
]


def interval(a, b):
    return arb(str((a+b)/2), str((b-a)/2))


def upper_fraction(z):
    return Q(str(z.upper().fmpq()))


def sqrt_nonnegative(z):
    if z < 0:
        raise ValueError("No nonnegative values")
    if z.lower() < 0:
        return arb(0).union(z.upper().sqrt())
    return z.sqrt()


def check_box(box, tau):
    """
    Return (status, bound), or None if subdivision is needed.

    All statements concern the portion satisfying y < x.
    """
    a, b, e, f = box

    # Every point in this rectangle satisfies y >= x.
    if e >= b:
        return "order", None

    # Enclose the intersection with y < x in a smaller rectangle.
    # Every relevant point satisfies x >= e and y <= b.
    a = max(a, e)
    f = min(f, b)

    x, y = interval(a, b), interval(e, f)
    x2 = interval(a*a, b*b)
    y2 = interval(e*e, f*f)
    c2 = interval(1-b*b, 1-a*a)
    d2 = interval(1-f*f, 1-e*e)

    c = sqrt_nonnegative(c2)    # cos(phi)
    d = sqrt_nonnegative(d2)    # cos(psi)
    u = x*d+c*y                # sin(phi+psi)
    v = c*d-x*y                # cos(phi+psi)

    # D = Delta/4 = u^2 E / (4 d^2 x^4).
    # E remains defined on the singular edges.
    E = (
        4*d2*c*x2
        - 4*d*c2*y2*(1-d)
        - (x2-c*u*y*(2*d-1))**2
    )
    if E < 0:
        return "discriminant", None

    if not (x2 > 0 and d > 0 and u > 0):
        return None

    B = c*y2/(d*x2)
    K = c*u*u/x2
    H = (u+K*y)/d
    J = y*v/u
    C = 1-B
    D = K*(1-B*(1-d))-(H/2-K*y)**2

    if not D.is_finite():
        return None
    if D < 0:
        return "discriminant", None

    V = -K*J+tau*sqrt_nonnegative(D)

    # On D >= 0:
    # K*delta_hat = V^2 + H^2/4 > 0.
    #
    # f_tau = min(F1,F2).
    F1 = K+C+H*y+2*(1-J)*V
    F2 = K+3*C+H*y-2*J*V

    if not (F1.is_finite() and F2.is_finite()):
        return None

    bound = min(upper_fraction(F1), upper_fraction(F2))
    if bound < TARGET:
        return "safe", bound
    return None


def decimal_upper(q, digits=8):
    scale = 10**digits
    n = -((-q.numerator*scale)//q.denominator)
    return f"{n//scale}.{n%scale:0{digits}d}"


def certify(tau):
    if tau not in TAUS:
        raise ValueError("tau must be -1 or +1")

    # Separate stack and subdivision tree for each sign.
    stack = [(box, 0) for box in ROOTS]
    leaves = []
    counts = dict(safe=0, order=0, discriminant=0)
    maximum = Q(0)
    deepest = 0

    while stack:
        box, depth = stack.pop()
        deepest = max(deepest, depth)
        result = check_box(box, tau)

        if result is not None:
            status, bound = result
            leaves.append((box, status, bound))
            counts[status] += 1
            if status == "safe":
                maximum = max(maximum, bound)
            continue

        if depth >= MAX_DEPTH:
            raise RuntimeError(
                f"UNRESOLVED for tau={tau}: {box}"
            )

        a, b, e, f = box
        if b-a >= f-e:
            m = (a+b)/2
            children = [(a, m, e, f), (m, b, e, f)]
        else:
            m = (e+f)/2
            children = [(a, b, e, m), (a, b, m, f)]

        stack.extend((child, depth+1) for child in children)

    print(f"tau={tau:+d}: SUCCESS")
    print("  Certified boxes:", counts["safe"])
    print("  Excluded by y >= x:", counts["order"])
    print("  Excluded by Delta < 0:", counts["discriminant"])
    print("  Unresolved: 0; maximum depth:", deepest)
    print("  Certified upper bound:", decimal_upper(maximum))
    return leaves


def plot_boxes(leaves_by_tau, xlim=(0, 1), ylim=(0, 1)):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    norm = Normalize(vmin=3.5, vmax=3.95)

    for tau, ax in zip(TAUS, axes):
        all_patches = []
        safe_patches = []
        values = []

        for box, status, bound in leaves_by_tau[tau]:
            a, b, e, f = map(float, box)  # Drawing only.

            if (
                b < xlim[0] or a > xlim[1]
                or f < ylim[0] or e > ylim[1]
            ):
                continue

            patch = Rectangle((a, e), b-a, f-e)

            # Include ALL boxes, including both exclusion types.
            all_patches.append(patch)

            if status == "safe":
                safe_patches.append(patch)
                values.append(float(bound))

        ax.set_facecolor("#e5e7eb")

        # First draw the colored interiors.
        colored = PatchCollection(
            safe_patches,
            cmap="viridis",
            norm=norm,
            edgecolor="none",
            zorder=1,
        )
        colored.set_array(values)
        ax.add_collection(colored)

        # Mark the small-angle square.
        ax.add_patch(Rectangle(
            (0, 0), float(CUT), float(CUT),
            facecolor="white",
            edgecolor="#9ca3af",
            hatch="///",
            linewidth=.8,
            zorder=2,
        ))

        # Crucial correction: draw EVERY box outline above the mask.
        ax.add_collection(PatchCollection(
            all_patches,
            facecolor="none",
            edgecolor="#64748b",
            linewidths=.20,
            zorder=4,
        ))

        ax.set(
            xlim=xlim,
            ylim=ylim,
            xlabel=r"$\sin\phi$",
            ylabel=r"$\sin\psi$",
            title=rf"$\tau={tau:+d}$",
        )
        ax.set_aspect("equal", adjustable="box")

    return fig


if __name__ == "__main__":
    leaves_by_tau = {
        tau: certify(tau) for tau in TAUS
    }

    filename = "boxes"

    fig = plot_boxes(leaves_by_tau, (0, 1), (0, 1))

    plt.savefig(filename + ".eps", format="eps", bbox_inches="tight")
    #fig.savefig(filename + ".png", dpi=300)
    plt.show()
