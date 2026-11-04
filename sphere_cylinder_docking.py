from fractions import Fraction as Q
from time import monotonic

from flint import arb, ctx

ctx.prec = 160
TARGET = Q(3999, 1000)
CUTL = Q(1, 11)
CUTR = Q(127, 128)
MAX_DEPTH = 64
MAX_VISITED = 2_000_000
TAUS = (-1, 1)

ROOTS = [
    (CUTL, CUTR, Q(0), CUTR)
]

def interval(a, b):
    return arb(str((a+b)/2), str((b-a)/2))

def upper_fraction(z):
    return Q(str(z.upper().fmpq()))

def sqrt_nonnegative(z):
    """Enclose sqrt(z intersect [0,infinity)); never accept negative D."""
    if z < 0:
        raise ValueError("The interval has no nonnegative values")
    if z.lower() < 0:
        return arb(0).union(z.upper().sqrt())
    return z.sqrt()

# Given X = sin(phi) and Y = sin(psi), compute s = tan(phi/2) and r = tan(psi/2)
# followed by u = tan((phi+psi)/2) and z = tan(psi/2) / u
def corner_half(X, Y):
    X, Y = arb(str(X)), arb(str(Y))
    s = X/(1+sqrt_nonnegative(1-X*X))
    r = Y/(1+sqrt_nonnegative(1-Y*Y))
    u = (s+r)/(1-s*r)
    return u, r/u

# Coefficients of P(q,z), listed by increasing powers of q and z.
P_ROWS = (
    (1,-4,4),
    (0,0,-3,10,-7,10,-4),
    (0,0,-3,8,-1,10,0,-2),
    (0,0,0,-2,8,-2,7,0,-1),
    (0,0,0,0,0,2,-1,2),
)


"""Return U, or None, where f_tau <= U on the acute region."""
def half_angle_bound(y, d, u, v, box): # u = sin(phi+psi), v = cos(phi+psi)
    if not (v >= 0 and u > 0): # fail to have 0 < phi + psi <= pi/2
        return None

    # On the acute rectangle, t increases with both coordinates;
    # z decreases with x and increases with y.
    a, b, e, f = box
    # we use the facts u(a,e) <= u(x,y) <= u(b,f), z(b,e) <= z(x,y) <= z(a,f)
    u = corner_half(a,e)[0].union(corner_half(b,f)[0]) # u := tan((phi+psi)/2)
    z = corner_half(b,e)[1].union(corner_half(a,f)[1]) # z := tan(psi/2) / u
    
    u2, z2 = u*u, z*z

    p1 = -z2*(1+z2)*(4*z2-10*z+3)
    p2 = -z2*(2*z**5-10*z**3+z2-8*z+3)
    p3 = -z**3*(1+z2)*(z**3-8*z+2)
    p4 = z**5*(2*z2-z+2)
    P = (1-2*z)**2 + u2*(p1+u2*(p2+u2*(p3+u2*p4))) # P(u,z)

    Q = (1+u2)*(1-z)**2*(1-u2*z2)*(1+u2*z)**2*(1+u2*z2) # Q(u,z)

    if not Q > 0:
        return None
    U = 4 - 2 * u2 * P / Q
    return U if U.is_finite() else None

def branch_bound(F1, F2):
    if not (F1.is_finite() and F2.is_finite()):
        return None
    return min(upper_fraction(F1), upper_fraction(F2))

def check_box(box, tau):
    a, b, e, f = box
    if e >= b:
        return "order", None # fail to have 0 < y < x < 1

    x, y = interval(a, b), interval(e, f)                   # sin(phi), sin(psi)
    x2, y2 = interval(a*a, b*b), interval(e*e, f*f)         # sin^2(phi), sin^2(psi)
    c2, d2 = interval(1-b*b, 1-a*a), interval(1-f*f, 1-e*e) # cos^2(phi), cos^2(psi)
    c, d = sqrt_nonnegative(c2), sqrt_nonnegative(d2)       # cos(phi), cos(psi)
    u, v = x*d+c*y, c*d-x*y                                 # sin(phi+psi), cos(phi+psi)

    U = half_angle_bound(y, d, u, v, (a, b, e, f))
    if U is not None:
        bound = upper_fraction(U)
        if bound < TARGET:
            return "safe", bound

    # D = Delta/4 = u^2 E / (4 d^2 x^4).
    # The expression E is defined even on singular edges.
    E = (4*d2*c*x2 - 4*d*c2*y2*(1-d)
         - (x2-c*u*y*(2*d-1))**2)
    if E < 0:
        return "discriminant", None

    D = u*u * E / (4 * d*d * x2 * x2)
    sqrt_D = sqrt_nonnegative(D)
    
    r = y/x
    s = d+c*r

    B = c*y2/(d*x2)

    K = (c*u*u/x2).intersection(c*s*s)            # two enclosures of the same exact K
    H = ((u+K*y)/d).intersection(x*s*(1+c*r*s)/d) # two enclosures of the same exact H
    J = (y*v/u).intersection(r*v/s)               # two enclosures of the same exact J

    C = 1-B

    V = -K*J+tau*sqrt_D
    F1 = K+C+H*y+2*(1-J)*V
    F2 = K+3*C+H*y-2*J*V
    candidates = [F1, F2]

    bounds = [upper_fraction(F) for F in candidates if F.is_finite()]
    if bounds:
        bound = min(bounds)
        if bound < TARGET:
            return "safe", bound
    return None


def decimal_upper(q, digits=12):
    scale = 10**digits
    n = -((-q.numerator*scale)//q.denominator)
    return f"{n//scale}.{n%scale:0{digits}d}"


def split_choices(box):
    a,b,e,f = box
    mx,my = (a+b)/2,(e+f)/2
    return [
        [(a,mx,e,f),(mx,b,e,f)],
        [(a,b,e,my),(a,b,my,f)],
    ]

def merge_certified(leaves, check):
    """Merge adjacent rectangles only after certifying their exact union."""
    from collections import defaultdict
    while True:
        previous_count = len(leaves)
        for axis in (0,1):
            groups = defaultdict(list)
            for leaf in leaves:
                a,b,e,f = leaf[0]
                groups[(e,f) if axis == 0 else (a,b)].append(leaf)
            merged = []
            for group in groups.values():
                group.sort(key=lambda item: item[0][0 if axis == 0 else 2])
                row = []
                for current in group:
                    if row:
                        aa,bb,ee,ff = row[-1][0]
                        a,b,e,f = current[0]
                        adjacent = bb == a if axis == 0 else ff == e
                        if adjacent:
                            union = ((aa,b,ee,ff) if axis == 0
                                     else (aa,bb,ee,f))
                            result = check(union)
                            if result is not None:
                                row[-1] = (union,*result)
                                continue
                    row.append(current)
                merged.extend(row)
            leaves = merged
        if len(leaves) == previous_count:
            return leaves

def certify(tau):
    if tau not in TAUS:
        raise ValueError("tau must be -1 or +1")
    stack = [(box,0) for box in ROOTS]
    leaves, cache = [], {}
    deepest = visited = checked = 0
    started = monotonic()
    print(f"tau={tau:+d}: starting", flush=True)

    def cached_check(box):
        nonlocal checked
        if box not in cache:
            if checked >= MAX_VISITED:
                raise RuntimeError(
                    f"tau={tau:+d}: interval-check budget exhausted; "
                    "no complete certificate"
                )
            checked += 1
            cache[box] = check_box(box,tau)
        return cache[box]

    while stack:
        box,depth = stack.pop()
        visited += 1
        deepest = max(deepest,depth)
        if visited % 10_000 == 0:
            print(
                f"  visited={visited:,}; checks={checked:,}; "
                f"leaves={len(leaves):,}; pending={len(stack)}; "
                f"elapsed={monotonic()-started:.1f}s",
                flush=True,
            )
        result = cached_check(box)
        if result is not None:
            leaves.append((box,*result))
            continue
        if depth >= MAX_DEPTH:
            raise RuntimeError(
                f"UNRESOLVED for tau={tau:+d}, depth={depth}: {box}; "
                "no complete certificate"
            )

        # Try both directions; prefer the one with fewer unresolved children.
        # Break ties by the longer-side rule. This affects efficiency only:
        # both children of the selected split are always retained.
        choices = split_choices(box)
        a,b,e,f = box
        preferred = 0 if b-a >= f-e else 1
        axis = min(
            (0,1),
            key=lambda k: (
                sum(cached_check(ch) is None for ch in choices[k]),
                k != preferred,
            ),
        )
        stack.extend((child,depth+1) for child in choices[axis])

    initial_count = len(leaves)
    leaves = merge_certified(leaves,cached_check)
    root_area = sum((b-a)*(f-e) for a,b,e,f in ROOTS)
    leaf_area = sum((b-a)*(f-e) for (a,b,e,f),_,_ in leaves)
    if leaf_area != root_area:
        raise RuntimeError("Rectangle area invariant failed")

    counts = {s:sum(status == s for _,status,_ in leaves)
              for s in ("safe","order","discriminant")}
    maximum = max(bound for _,status,bound in leaves if status == "safe")
    print(f"tau={tau:+d}: SUCCESS")
    print("  Certified boxes:",counts["safe"])
    print("  Excluded by y >= x:",counts["order"])
    print("  Excluded by Delta < 0:",counts["discriminant"])
    print("  Total leaves before/after merging:",initial_count,len(leaves))
    print("  Unresolved: 0; maximum subdivision depth:",deepest)
    print("  Visited tree nodes / interval checks:",visited,checked)
    print("  Certified upper bound:",decimal_upper(maximum))
    print(f"  Time: {monotonic()-started:.2f}s",flush=True)
    return leaves


def plot_boxes(leaves_by_tau, xlim=(0, 1), ylim=(0, 1)):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle, Polygon

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    norm = Normalize(vmin=3.5, vmax=float(TARGET))
    for tau, ax in zip(TAUS, axes):
        all_patches, safe_patches, values = [], [], []
        for box, status, bound in leaves_by_tau[tau]:
            a, b, e, f = map(float, box)  # Drawing only.
            if b < xlim[0] or a > xlim[1] or f < ylim[0] or e > ylim[1]:
                continue
            patch = Rectangle((a, e), b-a, f-e)
            all_patches.append(patch)
            if status == "safe":
                safe_patches.append(patch)
                values.append(float(bound))

        ax.set_facecolor("#e5e7eb")
        colored = PatchCollection(
            safe_patches, cmap="viridis", norm=norm,
            edgecolor="none", zorder=1,
        )
        colored.set_array(values)
        ax.add_collection(colored)
        # /// regions
        ax.add_patch(Rectangle(
            (0, 0), float(CUTL), 1, facecolor="white",
            edgecolor="#9ca3af", hatch="///", linewidth=.8, zorder=2,
        ))
        ax.add_patch(Rectangle(
            (float(CUTR), 0), 1 - float(CUTR), 1, facecolor="white",
            edgecolor="#9ca3af", hatch="///", linewidth=.8, zorder=2,
        ))
        ax.add_patch(Rectangle(
            (float(CUTL), float(CUTR)), float(CUTR) - float(CUTL), 1 - float(CUTR), facecolor="white",
            edgecolor="#9ca3af", hatch="///", linewidth=.8, zorder=2,
        ))
        # Draw every outline ABOVE the gray mask, including excluded boxes.
        ax.add_collection(PatchCollection(
            all_patches, facecolor="none", edgecolor="#64748b",
            linewidths=.20, zorder=4,
        ))
        ax.set(
            xlim=xlim, ylim=ylim, xlabel=r"$\sin\phi$", ylabel=r"$\sin\psi$",
            title=rf"$\tau={tau:+d}$",
        )
        ax.set_aspect("equal", adjustable="box")
    fig.colorbar(
        colored, ax=list(axes), shrink=.75, extend="min",
        label="Certified upper bound on each box",
    )
    return fig


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--output-prefix", default="boxes")
    args = parser.parse_args()

    leaves_by_tau = {tau: certify(tau) for tau in TAUS}
    if args.no_plot:
        return
    import matplotlib.pyplot as plt

    print("Building figure...", flush=True)
    fig = plot_boxes(leaves_by_tau)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    
    for extension in ["png"]: #["eps", "png"]:
        filename = str(prefix)+"."+extension
        print(f"Saving {filename}...", flush=True)
        fig.savefig(filename, format=extension, dpi=300, bbox_inches="tight")
    if args.no_show:
        plt.close(fig)
    else:
        print("Figures saved. Close the plot window to finish.", flush=True)
        plt.show()


if __name__ == "__main__":
    main()
