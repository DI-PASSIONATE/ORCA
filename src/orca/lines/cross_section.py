"""
Quasi-static 2-D field solver for the cross-section of a transmission line.

Computes the series impedance R' + j w L' and the capacitance C' per metre from the geometry
and the layer stack, with numpy and scipy only::

    section = cross_section(sg13g2(), "TopMetal2", "Metal5", width=8.0)
    impedance = SeriesImpedance(section)  # solved once, takes seconds
    z = impedance(f)  # Ohm/m, any frequency up to fmax at once
    c = capacitance(section)  # F/m

Quadratic elements on a graded rectangular grid cover one half of the symmetric cross-section.
The magnetic field is magnetoquasistatic with the conductors meshed inside, so skin effect,
proximity effect and thin ground planes are included. The electric field sees every dielectric
of the stack and the conformal passivation. Lengths are in µm, results in SI units per metre.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
C0 = 299792458.0

#: single: one line, the current returns in the ground. even, odd: a pair, values per line.
ModeName = Literal["single", "even", "odd"]
Passivation = Literal["IHP", "passi3D", "planar"]
#: Conductor of the right half: x0, x1, z0, z1 [µm] and conductivity [S/m].
Rectangle = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class LayerStack:
    """
    Metals and dielectrics of a chip process.

    Attributes:
        name: Label of the stack.
        metals: Layer name to (bottom [µm], thickness [µm], conductivity [S/m]).
        dielectrics: (z0, z1, relative permittivity, loss tangent) from bottom to top,
            without gaps from minus to plus infinity.
        conformal: (layer, distance, z0, z1, relative permittivity, loss tangent) of material
            that follows the conductors of a layer up to this lateral distance. Later entries
            replace earlier ones.
    """

    name: str
    metals: dict[str, tuple[float, float, float]]
    dielectrics: tuple[tuple[float, float, float, float], ...]
    conformal: tuple[tuple[str, float, float, float, float, float], ...] = ()


def sg13g2(passivation: Passivation = "IHP", *, silicon: bool = True) -> LayerStack:
    """
    IHP SG13G2, with the dimensions and conductivities of ``SG13G2_FEM_200um_passi3D.xml``.

    Args:
        passivation: ``IHP`` follows the process specification (0.3 µm oxide and 0.3 µm nitride
            on the sides of TopMetal2, 1.5 µm and 0.4 µm on top), ``passi3D`` is the conformal
            shape of gds2palace (oxide only), ``planar`` the flat one of ``SG13G2_200um.xml``.
        silicon: False replaces the substrate by air, as in ``SG13G2_nosub.xml``.
    """
    metals = {
        "Metal1": (1.04, 0.42, 2.164e7),
        "Metal2": (2.00, 0.49, 2.319e7),
        "Metal3": (3.03, 0.49, 2.319e7),
        "Metal4": (4.06, 0.49, 2.319e7),
        "Metal5": (5.09, 0.49, 2.319e7),
        "TopMetal1": (6.4303, 2.0, 2.78e7),
        "TopMetal2": (11.2303, 3.0, 3.03e7),
    }
    inf, oxide, nitride = np.inf, 4.1, 6.6
    substrate = (-inf, 0.0, 11.9 if silicon else 1.0, 0.0)
    if passivation == "planar":
        flat = (
            substrate,
            (0.0, 15.7303, oxide, 0.0),
            (15.7303, 16.1303, nitride, 0.0),
            (16.1303, inf, 1.0, 0.0),
        )
        return LayerStack("sg13g2_planar", metals, flat)
    layers = (
        substrate,
        (0.0, 12.7303, oxide, 0.0),
        (12.7303, 13.1303, nitride, 0.0),
        (13.1303, inf, 1.0, 0.0),
    )
    conformal = {
        "IHP": (
            ("TopMetal2", 0.6, 12.7303, 16.1303, nitride, 0.0),
            ("TopMetal2", 0.3, 11.2303, 15.7303, oxide, 0.0),
        ),
        "passi3D": (("TopMetal2", 0.6, 11.2303, 16.1303, oxide, 0.0),),
    }[passivation]
    return LayerStack(f"sg13g2_{passivation}", metals, layers, conformal)


@dataclass(frozen=True)
class CrossSection:
    """Right half of a symmetric cross-section: conductors of the signal and of the ground."""

    stack: LayerStack
    signal: tuple[Rectangle, ...]
    ground: tuple[Rectangle, ...]
    layers: tuple[str, ...]  # layer names in the order signal + ground
    pair: bool

    @property
    def conductors(self) -> tuple[Rectangle, ...]:
        return self.signal + self.ground


def cross_section(
    stack: LayerStack,
    signal: str,
    ground: str | tuple[str, ...],
    width: float,
    *,
    side_gap: float | None = None,
    pair_gap: float | None = None,
    margin: float = 200.0,
) -> CrossSection:
    """
    Conductors of a line over (or between) ground planes.

    Args:
        stack: Layer stack.
        signal: Layer of the line.
        ground: Layer of the ground plane, or several of them for a stripline.
        width: Line width [µm].
        side_gap: Gap to a ground on both sides in the signal layer [µm]. This ground ends
            where the plane ends and is at the same potential.
        pair_gap: Gap between two equal lines [µm].
        margin: Ground plane beside the outer edge of the line [µm].

    Raises:
        ValueError: Signal and ground are the same layer.
    """
    planes = (ground,) if isinstance(ground, str) else tuple(ground)
    if signal in planes:
        raise ValueError("Signal and ground are in the same layer; use side_gap for that ground.")
    z, thickness, sigma = stack.metals[signal]
    x0 = 0.0 if pair_gap is None else pair_gap / 2
    x1 = width / 2 if pair_gap is None else x0 + width
    conductors: list[Rectangle] = []
    layers = [signal]
    for layer in planes:
        bottom, height, conductivity = stack.metals[layer]
        conductors.append((0.0, x1 + margin, bottom, bottom + height, conductivity))
        layers.append(layer)
    if side_gap is not None:
        conductors.append((x1 + side_gap, x1 + margin, z, z + thickness, sigma))
        layers.append(signal)
    line = (x0, x1, z, z + thickness, sigma)
    return CrossSection(stack, (line,), tuple(conductors), tuple(layers), pair_gap is not None)


# 1-D matrices of quadratic elements (left, middle, right) for unit length
STIFFNESS = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]]) / 3
MASS = np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]]) / 30


def distinct(edges: dict[float, float], tolerance: float = 1e-6) -> dict[float, float]:
    """
    Merge edges that differ by rounding only.

    Two conductors that end at the same place may do so with a difference of 1e-15 µm. A cell of
    that width spoils the solution, by up to 25 % in L'.
    """
    merged: dict[float, float] = {}
    last = -np.inf
    for position in sorted(edges):
        if position - last < tolerance:
            merged[last] = min(merged[last], edges[position])
        else:
            last = position
            merged[position] = edges[position]
    return merged


def graded_axis(
    edges: dict[float, float], limits: tuple[float, float], growth: float
) -> np.ndarray:
    """Grid lines through all edges; the step is ``edges[x]`` at x and grows with the distance."""
    edges = distinct(edges)
    position = np.array(sorted(edges))
    step = np.array([edges[x] for x in position])
    points = np.unique(np.r_[limits[0], position, limits[1]])
    ratio = np.geomspace(1e-4, 0.5, 60)
    axis = [points[:1]]
    for a, b in pairwise(points):
        u = a + (b - a) * np.r_[0, ratio, 1 - ratio[-2::-1], 1]
        density = 1 / (step + growth * abs(u[:, None] - position)).min(1)
        cells = np.r_[0, np.cumsum(np.diff(u) * (density[1:] + density[:-1]) / 2)]
        count = max(1, int(np.ceil(cells[-1] - 0.05)))
        lines = np.interp(np.linspace(0, cells[-1], count + 1)[1:], cells, u)
        lines[-1] = b
        axis.append(lines)
    return np.concatenate(axis)


class Grid:
    """Quadratic elements on the rectangles between the grid lines x and z (µm)."""

    def __init__(self, x: np.ndarray, z: np.ndarray):
        self.hx, self.hz = np.diff(x) * 1e-6, np.diff(z) * 1e-6
        nx, nz = len(self.hx), len(self.hz)
        self.nx, self.nz = 2 * nx + 1, 2 * nz + 1
        self.n = self.nx * self.nz
        i, j = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
        self.i, self.j = i.ravel(), j.ravel()
        a, b = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
        a, b = a.ravel(), b.ravel()
        self.dof = (2 * self.i[:, None] + a) * self.nz + 2 * self.j[:, None] + b
        self.x = ((x[1:] + x[:-1]) / 2)[self.i]  # cell centres
        self.z = ((z[1:] + z[:-1]) / 2)[self.j]
        self.node_x, self.node_z = np.empty(self.nx), np.empty(self.nz)
        self.node_x[::2], self.node_z[::2] = x, z
        self.node_x[1::2], self.node_z[1::2] = (x[1:] + x[:-1]) / 2, (z[1:] + z[:-1]) / 2
        self._stiff_x = STIFFNESS[np.ix_(a, a)] * MASS[np.ix_(b, b)]
        self._stiff_z = MASS[np.ix_(a, a)] * STIFFNESS[np.ix_(b, b)]
        self._mass = MASS[np.ix_(a, a)] * MASS[np.ix_(b, b)]
        weight = np.array([1, 4, 1]) / 6
        self._weight = weight[a] * weight[b]

    def _assemble(self, values: np.ndarray, cells: np.ndarray | slice) -> sp.csc_matrix:
        dof = self.dof[cells]
        index = np.repeat(dof, 9, 1).ravel(), np.tile(dof, (1, 9)).ravel()
        return sp.coo_matrix((values.ravel(), index), (self.n, self.n)).tocsc()

    def stiffness(self, c: np.ndarray) -> sp.csc_matrix:
        """Integral of c grad(u) grad(v)."""
        hx, hz = self.hx[self.i], self.hz[self.j]
        along_x = (hz / hx * c)[:, None, None] * self._stiff_x
        return self._assemble(along_x + (hx / hz * c)[:, None, None] * self._stiff_z, slice(None))

    def mass(self, cells: np.ndarray) -> tuple[sp.csc_matrix, np.ndarray, float]:
        """Integral of u v and of v over the cells, and their area [m²]."""
        area = (self.hx[self.i] * self.hz[self.j])[cells]
        load = np.zeros(self.n)
        np.add.at(load, self.dof[cells].ravel(), (area[:, None] * self._weight).ravel())
        matrix = self._assemble(area[:, None, None] * self._mass, cells)
        return matrix, load, float(area.sum())

    def inside(self, r: Rectangle) -> np.ndarray:
        """Mask of the cells in a rectangle."""
        return (self.x > r[0]) & (self.x < r[1]) & (self.z > r[2]) & (self.z < r[3])

    def nodes(self, r: Rectangle) -> np.ndarray:
        """Mask of the nodes in or on a rectangle."""
        e = 1e-6
        in_x = (self.node_x >= r[0] - e) & (self.node_x <= r[1] + e)
        in_z = (self.node_z >= r[2] - e) & (self.node_z <= r[3] + e)
        return np.logical_and.outer(in_x, in_z).ravel()

    def boundary(self, *, symmetry_plane: bool) -> np.ndarray:
        """Mask of the outer boundary nodes, with or without the plane x = 0."""
        mask = np.zeros((self.nx, self.nz), bool)
        mask[-1] = mask[:, 0] = mask[:, -1] = True
        mask[0] |= symmetry_plane
        return mask.ravel()


def extents(section: CrossSection) -> tuple[float, float]:
    """Smallest conductor dimension and largest size of the cross-section [µm]."""
    line = section.signal[0]
    sizes = [(line[1] - line[0]) * (1 if section.pair else 2)]
    sizes += [r[3] - r[2] for r in section.conductors]
    if section.pair:
        sizes.append(2 * line[0])
    sizes += [r[0] - line[1] for r in section.ground if r[0] > 0]
    top = max(r[3] for r in section.conductors)
    return min(sizes), max(line[1], top - min(r[2] for r in section.conductors))


def wall_distance(largest: float) -> float:
    """Distance of the conducting outer wall from which on it no longer matters [µm]."""
    return max(300.0, 15 * largest)


class SeriesImpedance:
    """
    Series impedance Z' = R' + j w L' [Ohm/m] of a cross-section, as a function of frequency.

    The field problem (K + s M) A = s B U has real symmetric matrices, so it is an R-L network
    with real poles. Solutions at a few real s span a small subspace; projected on it the system
    holds from 0 Hz to fmax.

    Args:
        section: Cross-section.
        mode: ``single``, ``even`` or ``odd``.
        fmax: Highest frequency [Hz].
        step: Grid step at the conductor edges [µm], by default from the skin depth at fmax.
        growth: Growth of the step with the distance from the edges.
        axes: Grid lines x and z to use instead of the own ones [µm].
    """

    def __init__(
        self,
        section: CrossSection,
        mode: ModeName = "single",
        *,
        fmax: float = 500e9,
        step: float | None = None,
        growth: float = 0.35,
        expansion_points: int = 13,
        axes: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.mode = mode
        smallest, largest = extents(section)
        if axes is None:
            sigma = max(r[4] for r in section.conductors)
            skin_depth = 1e6 / np.sqrt(np.pi * fmax * MU0 * sigma)
            h = step or min(skin_depth / 4, smallest / 5)
            wall = wall_distance(largest)
            x = {v: h for r in section.conductors for v in r[:2] if v > 0}
            z = {v: h for r in section.conductors for v in r[2:4]}
            axes = (
                graded_axis(x, (0.0, max(x) + wall), growth),
                graded_axis(z, (min(z) - wall, max(z) + wall), growth),
            )
        grid = Grid(*axes)
        free = np.flatnonzero(~grid.boundary(symmetry_plane=mode == "odd"))
        stiffness = grid.stiffness(np.full(len(grid.i), 1 / MU0))[free][:, free]
        mass = sp.csc_matrix((grid.n, grid.n))
        loads, conductance = [], []
        for group in (section.signal, section.ground):
            load, total = np.zeros(grid.n), 0.0
            for r in group:
                matrix, vector, area = grid.mass(grid.inside(r))
                mass += r[4] * matrix
                load += r[4] * vector
                total += r[4] * area
            loads.append(load)
            conductance.append(total)
        mass = mass[free][:, free]
        load = np.array(loads).T[free]
        shifts = 2 * np.pi * np.geomspace(fmax / 3000, 12 * fmax, expansion_points)
        basis = np.hstack([splu((stiffness + s * mass).tocsc()).solve(load) for s in shifts])
        basis, size, _ = np.linalg.svd(basis / np.linalg.norm(basis, axis=0), full_matrices=False)
        basis = basis[:, size > 1e-11 * size[0]]
        self._conductance = np.diag(conductance)
        self._stiffness = basis.T @ (stiffness @ basis)
        self._mass = basis.T @ (mass @ basis)
        self._load = basis.T @ load

    def _at(self, f: float) -> complex:
        s = 2j * np.pi * f
        field = np.linalg.solve(self._stiffness + s * self._mass, self._load)
        admittance = self._conductance - s * self._load.T @ field
        if self.mode == "odd":  # the ground is at zero potential in the symmetry plane
            return 1 / admittance[0, 0]
        drop = np.linalg.solve(admittance, [1, -1])
        return (drop[0] - drop[1]) * (0.5 if self.mode == "single" else 1.0)

    def __call__(self, f: np.ndarray) -> np.ndarray:
        return np.array([self._at(x) for x in np.atleast_1d(f)])


def dc_resistance(section: CrossSection, mode: ModeName = "single") -> float:
    """Series resistance at 0 Hz [Ohm/m] in closed form."""
    signal, ground = (
        sum(r[4] * (r[1] - r[0]) * (r[3] - r[2]) * 1e-12 for r in group)
        for group in (section.signal, section.ground)
    )
    if mode == "odd":
        return 1 / signal
    return (1 / signal + 1 / ground) * (0.5 if mode == "single" else 1.0)


def permittivity(section: CrossSection, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Relative permittivity at the given points; complex with lossy dielectrics."""
    eps = np.zeros(len(x), complex)
    for z0, z1, value, tan_delta in section.stack.dielectrics:
        eps[(z > z0) & (z < z1)] = value * (1 - 1j * tan_delta)
    for layer, reach, z0, z1, value, tan_delta in section.stack.conformal:
        near = [
            np.maximum(np.maximum(r[0] - x, x - r[1]), 0) < reach
            for r, name in zip(section.conductors, section.layers, strict=True)
            if name == layer
        ]
        if near:
            eps[np.any(near, 0) & (z > z0) & (z < z1)] = value * (1 - 1j * tan_delta)
    if not (eps.real > 0).all():
        raise ValueError(f"The dielectrics of the stack {section.stack.name} leave a gap.")
    return eps if eps.imag.any() else eps.real


def dielectric_edges(
    section: CrossSection, x: dict[float, float], z: dict[float, float], largest: float
) -> None:
    """Add the dielectric boundaries to the edges x and z of the conductors, with a coarser step."""
    for z0, z1, *_ in section.stack.dielectrics:
        for v in (z0, z1):
            if np.isfinite(v):
                z.setdefault(v, 0.2 * max(1.0, largest / 30))
    for layer, reach, z0, z1, *_ in section.stack.conformal:
        for r, name in zip(section.conductors, section.layers, strict=True):
            if name == layer:
                z.setdefault(z0, 0.2)
                z.setdefault(z1, 0.2)
                for v in (r[0] - reach, r[1] + reach):
                    if v > 0:
                        x.setdefault(v, 0.15)


def capacitance(
    section: CrossSection,
    mode: ModeName = "single",
    *,
    step: float | None = None,
    growth: float = 0.35,
    axes: tuple[np.ndarray, np.ndarray] | None = None,
) -> complex:
    """
    Capacitance C' [F/m] with charge +Q on the signal and -Q on the ground.

    Complex, C' - j G'/w, when the stack has lossy dielectrics; per line for a pair.
    The arguments are those of :class:`SeriesImpedance`.
    """
    smallest, largest = extents(section)
    if axes is None:
        h = step or min(0.05, smallest / 5)
        wall = wall_distance(largest)
        x = {v: h for r in section.conductors for v in r[:2] if v > 0}
        z = {v: h for r in section.conductors for v in r[2:4]}
        dielectric_edges(section, x, z, largest)
        axes = (
            graded_axis(x, (0.0, max(x) + wall), growth),
            graded_axis(z, (min(z) - wall, max(z) + wall), growth),
        )
    grid = Grid(*axes)
    stiffness = grid.stiffness(EPS0 * permittivity(section, grid.x, grid.z))
    groups = [
        np.any([grid.nodes(r) for r in group], 0) for group in (section.signal, section.ground)
    ]
    fixed = groups[0] | groups[1] | grid.boundary(symmetry_plane=mode == "odd")
    free = ~fixed
    factor = splu(stiffness[free][:, free].tocsc())
    potentials = []
    for group in groups:
        u = group.astype(stiffness.dtype)
        u[free] = factor.solve(-(stiffness[free][:, fixed] @ u[fixed]))
        potentials.append(u)
    u = np.array(potentials).T
    c = u.T @ (stiffness @ u)
    if mode == "odd":
        return c[0, 0]
    neutral = (c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0]) / c.sum()
    return neutral * (2.0 if mode == "single" else 1.0)
