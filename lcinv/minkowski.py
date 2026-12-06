"""Gaussian image (facet normals + areas) -> convex polyhedron.

Minkowski problem solved as a convex minimisation over support distances h_i:
    E(h) = sum_i A_i h_i - ln V(h),      dV/dh_i = F_i(h) (actual facet area),
E is convex (Brunn-Minkowski: ln V concave) and its minimum satisfies F_i / V = A_i,
i.e. the facet areas match the Gaussian image up to scale (Little 1983; Lamberg 1993).
The areas are first projected to exact closure (sum A_i n_i = 0), otherwise E is
unbounded under translations.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import HalfspaceIntersection, ConvexHull


def close_areas(normals, areas):
    """Smallest multiplicative correction ``A_i (1 + n_i . v)`` that closes the Gaussian image (``sum A_i n_i = 0``).

    Parameters
    ----------
    normals : ndarray
        Facet normals, (N, 3).
    areas : ndarray
        Facet areas, (N,).

    Returns
    -------
    ndarray
        Corrected areas.
    """
    M = (normals * areas[:, None]).T @ normals
    v = np.linalg.solve(M, -(areas @ normals))
    return np.clip(areas * (1.0 + normals @ v), 1e-12, None)


def _polytope(normals, h):
    hs = HalfspaceIntersection(np.c_[normals, -h], np.zeros(3))
    return ConvexHull(hs.intersections)


def facet_areas(normals, hull):
    """Area of each target facet in a realised polytope (zero where the facet vanished)."""
    tri = hull.points[hull.simplices]
    ta = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    owner = np.argmax(hull.equations[:, :3] @ normals.T, axis=1)
    F = np.zeros(len(normals))
    np.add.at(F, owner, ta)
    return F


def reconstruct(normals, areas, maxiter=2000):
    """Convex polyhedron with given facet normals and (relative) areas.

    Parameters
    ----------
    normals : ndarray
        Facet normals, (N, 3).
    areas : ndarray
        Facet areas, e.g. ``ConvexInversion.areas(c)``.
    maxiter : int, optional
        Iterations of the minimisation.

    Returns
    -------
    vertices : ndarray
        (V, 3), volume 1, centred on the vertex centroid; z is the spin axis.
    faces : ndarray of int
        (F, 3) triangles, zero-based.

    Examples
    --------
    >>> v, f = reconstruct(M.normals_np, np.asarray(M.areas(c)))
    >>> area_mismatch(M.normals_np, np.asarray(M.areas(c)), v)  # 0 = exact
    """
    A = close_areas(normals, areas)
    A = A / A.sum() * 3.0  # scale so the solution has V^(1/3) ~ O(1)

    def fun(h):
        try:
            hull = _polytope(normals, h)
        except Exception:
            return 1e10, np.zeros_like(h)
        F = facet_areas(normals, hull)
        V = hull.volume
        return float(A @ h - np.log(V)), A - F / V

    h0 = np.ones(len(normals))
    r = minimize(fun, h0, jac=True, method="L-BFGS-B", bounds=[(1e-3, None)] * len(h0),
                 options=dict(maxiter=maxiter, gtol=1e-9, ftol=1e-13))
    hull = _polytope(normals, r.x)
    verts = hull.points - hull.points[hull.vertices].mean(axis=0)
    verts = verts / hull.volume ** (1 / 3)
    hull = ConvexHull(verts)
    faces = hull.simplices.copy()
    # orient triangles outward using the hull plane normals
    for k, f in enumerate(faces):
        p = verts[f]
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), hull.equations[k, :3]) < 0:
            faces[k] = f[::-1]
    return verts, faces


def area_mismatch(normals, areas, verts):
    """Half the L1 distance between the normalised target and realised facet areas (0 = exact, 1 =
    disjoint).
    """
    F = facet_areas(normals, ConvexHull(verts))
    A = close_areas(normals, areas)
    return float(np.sum(np.abs(F / F.sum() - A / A.sum())) / 2)


def write_obj(path, verts, faces, comment=""):
    """Write a triangle mesh as a Wavefront OBJ file.

    Parameters
    ----------
    path : str
    verts : ndarray
        (V, 3) vertices.
    faces : ndarray of int
        (F, 3) zero-based triangles (written one-based).
    comment : str, optional
        Header lines, each written after ``#``.
    """
    with open(path, "w") as f:
        for line in comment.splitlines():
            f.write(f"# {line}\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in faces:
            f.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")


def dimensions(verts):
    """Extents of a vertex set along body x, y and z (z = spin axis)."""
    return verts.max(axis=0) - verts.min(axis=0)


def volume(verts, faces):
    """Volume of a closed, outward-oriented triangle mesh (divergence theorem)."""
    p = verts[faces]
    return float(abs(np.sum(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]))) / 6.0))


def surface_area(verts, faces):
    """Surface area of a triangle mesh."""
    p = verts[faces]
    return float(0.5 * np.sum(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)))


def orient_convex(verts, faces):
    """Faces of a convex mesh, each ordered so that its normal points away from the vertex mean."""
    v = np.asarray(verts, float)
    f = np.array(faces, int)
    p = v[f]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    flip = np.einsum("ij,ij->i", n, p.mean(axis=1) - v.mean(axis=0)) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    return f


def mass_properties(verts, faces, convex=False):
    """Volume, centroid and inertia tensor of a closed triangle mesh of uniform (unit) density.

    The mesh is split into tetrahedra with the origin; each contributes its signed volume and
    second-moment tensor ``det(A) A C' A^T`` with ``C' = [[2,1,1],[1,2,1],[1,1,2]] / 120`` and
    ``A = [v0 v1 v2]``. The faces must be consistently oriented (either way round); with
    ``convex=True`` they are oriented first (`orient_convex`).

    Returns
    -------
    V : float
        Volume.
    centroid : ndarray, (3,)
    I : ndarray, (3, 3)
        Inertia tensor about the centroid (unit density).
    """
    if convex:
        faces = orient_convex(verts, faces)
    p = np.asarray(verts, float)[np.asarray(faces, int)]          # (nf, 3 vertices, 3 coords)
    det = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]))
    V = det.sum() / 6.0
    sgn = 1.0 if V >= 0 else -1.0
    V, det = abs(V), sgn * det
    cen = (det[:, None] * p.sum(axis=1)).sum(axis=0) / 24.0 / V
    Cp = (np.ones((3, 3)) + np.eye(3)) / 120.0
    A = np.transpose(p, (0, 2, 1))                                  # columns are the vertices
    C = np.einsum("f,fik,kl,fjl->ij", det, A, Cp, A)                # second moment about the origin
    C = C - V * np.outer(cen, cen)
    I = np.trace(C) * np.eye(3) - C
    return float(V), cen, 0.5 * (I + I.T)


def principal_axis_check(I, spin=(0.0, 0.0, 1.0), tol=0.01):
    """How the spin axis sits relative to the principal axes of an inertia tensor.

    Parameters
    ----------
    I : array_like, (3, 3)
        Inertia tensor (any density normalisation).
    spin : array_like, optional
        Spin axis in the same frame (body z).
    tol : float, optional
        Relative tolerance for equal moments: if the two largest moments agree to `tol`, the
        maximum-inertia "axis" is the plane they span (a nearly prolate body can spin about any
        axis perpendicular to its long axis), and the angle is measured to that plane.

    Returns
    -------
    dict
        ``angle_deg``: angle between the spin axis and the maximum-inertia axis (or plane);
        ``moments``: principal moments A <= B <= C divided by C; ``nearest_axis``: which principal
        axis lies closest to the spin axis, ``'max'``, ``'intermediate'`` or ``'min'``.
    """
    w, U = np.linalg.eigh(np.asarray(I, float))
    s = np.asarray(spin, float)
    s = s / np.linalg.norm(s)
    proj = (U.T @ s) ** 2                                           # squared cosines to each axis
    top = (w[-1] - w) / w[-1] <= tol
    ang = float(np.degrees(np.arccos(np.sqrt(np.clip(proj[top].sum(), 0.0, 1.0)))))
    names = ("min", "intermediate", "max")
    near = int(np.argmax(proj))
    if top[near]:
        near = 2
    return dict(angle_deg=ang, moments=[float(v) for v in w / w[-1]], nearest_axis=names[near])


#: Warn when the median spin-to-maximum-inertia angle exceeds this [deg] ...
INERTIA_WARN_ANGLE = 20.0
#: ... or when fewer than this fraction of the shapes spin closest to their maximum-inertia axis.
INERTIA_WARN_FRAC = 0.5


def inertia_summary(checks, maxlike=None):
    """Posterior summary of `principal_axis_check` results (one per shape).

    Returns
    -------
    dict or None
        ``n``; ``angle_deg`` (16th, 50th, 84th percentiles); ``frac_nearest`` (fraction of shapes
        whose spin axis lies closest to the max, intermediate or min inertia axis);
        ``moments_median`` (A/C, B/C, 1); ``maxlike`` (the check of the maximum-likelihood shape);
        ``warning`` (text, or None). Assumes uniform density.
    """
    if not checks:
        return None
    ang = np.array([c["angle_deg"] for c in checks])
    near = [c["nearest_axis"] for c in checks]
    frac = {k: float(np.mean([n == k for n in near])) for k in ("max", "intermediate", "min")}
    out = dict(n=len(checks), angle_deg=[float(v) for v in np.percentile(ang, [16, 50, 84])],
               frac_nearest=frac,
               moments_median=[float(v) for v in np.median([c["moments"] for c in checks], axis=0)],
               maxlike=maxlike, density="uniform",
               warning=None, note=None)
    if out["moments_median"][1] > 0.95:
        out["note"] = ("the two largest moments differ by less than 5 %: the maximum-inertia axis is "
                       "poorly defined, and so is the angle")
    if out["angle_deg"][1] > INERTIA_WARN_ANGLE or frac["max"] < INERTIA_WARN_FRAC:
        out["warning"] = ("for most posterior shapes the spin axis is not the axis of maximum inertia "
                          "(uniform density): a relaxed principal-axis rotator should spin about it. The "
                          "shape is probably poorly constrained along the spin axis (sparse or "
                          "low-aspect-coverage data); compare with the hybrid layer, which has a "
                          "principal-axis prior, and treat the z extent with caution")
    return out


def format_inertia(s):
    """One or two lines for the run log."""
    f = s["frac_nearest"]
    line = (f"principal axes (uniform density, {s['n']} shapes): spin vs max-inertia axis "
            f"{s['angle_deg'][1]:.1f} deg [{s['angle_deg'][0]:.1f}, {s['angle_deg'][2]:.1f}]; nearest "
            f"axis max {100 * f['max']:.0f} %, intermediate {100 * f['intermediate']:.0f} %, "
            f"min {100 * f['min']:.0f} %; moments A/C, B/C = {s['moments_median'][0]:.3f}, "
            f"{s['moments_median'][1]:.3f}")
    if s.get("warning"):
        line += "\nWARNING: " + s["warning"]
    if s.get("note"):
        line += "\nnote: " + s["note"]
    return line
