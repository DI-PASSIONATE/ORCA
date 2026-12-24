"""
Full-wave solution of a line cross-section: propagation of the line mode with dispersion.

The quasi-static solver of :mod:`.cross_section` neglects that the field spreads differently into
the dielectrics at high frequency. This module solves the same cross-section without that
assumption. :func:`dispersion` returns the ratio of both, which is smooth and close to 1.

Field ~ exp(j w t - g z), second-order edge elements for the transverse field and quadratic nodal
elements for Ez on the same graded grid. The conductors are volumes with their conductivity. The
eigenvalue problem A x = g² B x with et = g Et, ez = Ez,

    A = [curl curl - k0² eps, 0; 0, 0]    B = [mass, grad; grad^T, stiffness - k0² eps],

is complex symmetric and solved by inverse iteration from the quasi-static solution.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .cross_section import (
    C0,
    MASS,
    MU0,
    STIFFNESS,
    CrossSection,
    ModeName,
    SeriesImpedance,
    capacitance,
    dielectric_edges,
    extents,
    graded_axis,
    permittivity,
    wall_distance,
)

# integral of psi_a phi_i', psi: Legendre polynomials 0 and 1 (orthonormal), phi: quadratic elements
DERIVATIVE = np.array([[-1, 0, 1], [2 / 3**0.5, -4 / 3**0.5, 2 / 3**0.5]])


class Propagation(NamedTuple):
    """Propagation constant [1/m] of the line mode and the relative residual of the solution."""

    gamma: complex
    residual: float


class FullWaveMode:
    """
    Line mode of a cross-section between conducting walls.

    Args:
        section: Cross-section.
        mode: ``single``, ``even`` or ``odd``.
        step: Grid step at the conductor edges [µm].
        growth: Growth of the step with the distance from the edges.
        wall: Distance of the walls from the conductors [µm], by default far enough to not matter
            for a quasi-static field; a narrow ground plane needs more.
    """

    def __init__(
        self,
        section: CrossSection,
        mode: ModeName = "single",
        *,
        step: float = 0.2,
        growth: float = 0.8,
        wall: float | None = None,
    ):
        largest = extents(section)[1]
        distance = wall or wall_distance(largest)
        x_edges = {v: step for r in section.conductors for v in r[:2] if v > 0}
        z_edges = {v: step for r in section.conductors for v in r[2:4]}
        x_limits = (0.0, max(x_edges) + distance)
        z_limits = (min(z_edges) - distance, max(z_edges) + distance)
        dielectric_edges(section, x_edges, z_edges, largest)
        x = graded_axis({k: v for k, v in x_edges.items() if k < x_limits[1]}, x_limits, growth)
        z = graded_axis(
            {k: v for k, v in z_edges.items() if z_limits[0] < k < z_limits[1]}, z_limits, growth
        )
        self.axes = (x, z)
        nx, nz = len(x) - 1, len(z) - 1
        i, j = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij"))
        self._numbering(nx, nz, i, j, mode)
        self._matrices(np.diff(x)[i][:, None, None], np.diff(z)[j][:, None, None])
        cx, cz = (x[1:] + x[:-1])[i] / 2, (z[1:] + z[:-1])[j] / 2
        self._eps = permittivity(section, cx, cz).astype(complex)
        self._sigma = np.zeros(len(i))
        for r in section.conductors:
            cells = (cx > r[0]) & (cx < r[1]) & (cz > r[2]) & (cz < r[3])
            self._sigma[cells], self._eps[cells] = r[4], 1

    def _numbering(self, nx: int, nz: int, i: np.ndarray, j: np.ndarray, mode: ModeName) -> None:
        """Unknowns of every cell and the free ones among them."""
        node_x, node_z = 2 * nx + 1, 2 * nz + 1
        size_x, size_z, size_n = 2 * nx * node_z, node_x * 2 * nz, node_x * node_z
        self._size = size_x + size_z + size_n

        def local(m: int, n: int) -> tuple[np.ndarray, np.ndarray]:
            a, b = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
            return a.ravel(), b.ravel()

        i, j = i[:, None], j[:, None]
        a, b = local(2, 3)
        ex = (2 * i + a) * node_z + 2 * j + b
        a, b = local(3, 2)
        ez = size_x + (2 * i + a) * 2 * nz + 2 * j + b
        a, b = local(3, 3)
        longitudinal = size_x + size_z + (2 * i + a) * node_z + 2 * j + b
        self._dof = np.hstack([ex, ez, longitudinal])
        # Conducting walls outside; the plane x = 0 is a magnetic wall, for the odd mode electric
        fixed_x = np.zeros((2 * nx, node_z), bool)
        fixed_x[:, [0, -1]] = True
        fixed_z = np.zeros((node_x, 2 * nz), bool)
        fixed_z[-1] = True
        fixed_n = np.zeros((node_x, node_z), bool)
        fixed_n[-1] = fixed_n[:, 0] = fixed_n[:, -1] = True
        if mode == "odd":
            fixed_z[0] = fixed_n[0] = True
        fixed = np.concatenate([fixed_x.ravel(), fixed_z.ravel(), fixed_n.ravel()])
        self._free = np.flatnonzero(~fixed)

    def _matrices(self, hx: np.ndarray, hz: np.ndarray) -> None:
        """Element matrices without material; the order is ex, ez (transverse), then Ez."""
        cells, eye, area = len(hx), np.eye(2), hx * hz
        curl = -np.einsum("ac,db->abcd", DERIVATIVE, DERIVATIVE).reshape(6, 6)
        self._curl = np.zeros((cells, 12, 12))
        self._curl[:, :6, :6] = hx / hz * np.kron(eye, STIFFNESS)
        self._curl[:, 6:, 6:] = hz / hx * np.kron(STIFFNESS, eye)
        self._curl[:, :6, 6:], self._curl[:, 6:, :6] = curl, curl.T
        self._mass = np.zeros((cells, 12, 12))
        self._mass[:, :6, :6] = area * np.kron(eye, MASS)
        self._mass[:, 6:, 6:] = area * np.kron(MASS, eye)
        along_x = hz * np.einsum("ac,bd->abcd", DERIVATIVE, MASS).reshape(6, 9)
        along_z = hx * np.einsum("ac,bd->abcd", MASS, DERIVATIVE).reshape(6, 9)
        self._gradient = np.concatenate([along_x, along_z], 1)
        self._nodal = hz / hx * np.kron(STIFFNESS, MASS) + hx / hz * np.kron(MASS, STIFFNESS)
        self._nodal_mass = area * np.kron(MASS, MASS)

    def _assemble(self, values: np.ndarray) -> sp.csr_matrix:
        m = self._dof.shape[1]
        index = np.repeat(self._dof, m, 1).ravel(), np.tile(self._dof, (1, m)).ravel()
        matrix = sp.coo_matrix((values.ravel(), index), (self._size, self._size)).tocsr()
        return matrix[self._free][:, self._free]

    def __call__(self, f: float, start: complex, iterations: int = 12) -> Propagation:
        """
        Propagation constant at the frequency f [Hz].

        Args:
            f: Frequency [Hz].
            start: Quasi-static propagation constant [1/m]; the iteration finds the closest mode.
            iterations: Largest number of inverse iterations.
        """
        omega = 2 * np.pi * f
        material = (omega / C0 * 1e-6) ** 2 * self._eps - 1j * omega * MU0 * self._sigma * 1e-12
        material = material[:, None, None]
        left = np.zeros((len(material), 21, 21), complex)
        left[:, :12, :12] = self._curl - material * self._mass
        right = np.zeros((len(material), 21, 21), complex)
        right[:, :12, :12] = self._mass
        right[:, :12, 12:] = self._gradient
        right[:, 12:, :12] = self._gradient.transpose(0, 2, 1)
        right[:, 12:, 12:] = self._nodal - material * self._nodal_mass
        a, b = self._assemble(left), self._assemble(right)
        factor = splu(
            (a - start**2 * 1e-12 * b).tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            options={"SymmetricMode": True},
            diag_pivot_thresh=0.01,
        )
        x = np.random.default_rng(1).standard_normal(len(self._free)) + 0j
        value = 0j
        for _ in range(iterations):
            x = factor.solve(b @ x)
            x /= abs(x).max()
            previous, value = value, (x @ (a @ x)) / (x @ (b @ x))
            if abs(value - previous) < 1e-11 * abs(value):
                break
        gamma = complex(np.sqrt(value))
        gamma = gamma if gamma.real + gamma.imag > 0 else -gamma
        residual = np.linalg.norm(a @ x - value * (b @ x)) / np.linalg.norm(a @ x)
        return Propagation(gamma * 1e6, float(residual))


def with_via_wall(section: CrossSection, width: float = 5.0) -> CrossSection:
    """Connect a side ground to the ground plane by a via wall; apart they are two conductors."""
    line = section.signal[0]
    side = [r for r in section.ground if r[2] == line[2]]
    if not side:
        return section
    x0, x1, z0, *_ = side[0]
    half = min(width, (x1 - x0) / 2) / 2
    center = (x0 + x1) / 2
    wall = (center - half, center + half, section.ground[0][3], z0, 3e7)
    return CrossSection(
        section.stack,
        section.signal,
        (*section.ground, wall),
        (*section.layers, "Via"),
        section.pair,
    )


def dispersion(
    section: CrossSection, frequencies: np.ndarray, mode: ModeName = "single"
) -> tuple[np.ndarray, float]:
    """
    Full-wave over quasi-static propagation constant.

    Both are solved on the same coarse grid, whose error cancels to 0.006 % in the phase and
    0.06 % in the loss.

    Returns:
        Array of shape (2, len(frequencies)) with the ratio of the phase constants and of the
        attenuations, and the largest residual.
    """
    section = with_via_wall(section)
    solver = FullWaveMode(section, mode, wall=800.0)
    omega = 2 * np.pi * np.asarray(frequencies, float)
    z = SeriesImpedance(section, mode, axes=solver.axes)(frequencies)
    static = np.sqrt(z * 1j * omega * capacitance(section, mode, axes=solver.axes))
    modes = [solver(f, complex(g)) for f, g in zip(frequencies, static, strict=True)]
    gamma = np.array([m.gamma for m in modes])
    ratios = np.array([gamma.imag / static.imag, gamma.real / static.real])
    return ratios, max(m.residual for m in modes)
