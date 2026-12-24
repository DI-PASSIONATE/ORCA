"""
Lumped model of a transmission line for circuit simulators.

A chain of cells with the skin effect as R || L sections. Neighbouring series inductors are
coupled and the end cells have their own weights, which makes the chain exact to fourth order in
the phase per cell with positive elements only. The number of unknowns is that of a plain chain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.optimize import least_squares

from .cross_section import C0

if TYPE_CHECKING:
    from .model import TransmissionLine


class Ladder(NamedTuple):
    """
    Lumped elements of a line, per metre.

    The series branch of a cell is r0, the inductance and the sections, each a resistor parallel
    to an inductor. ``dispersion`` divided by the cell length is a capacitor across that branch.
    ``error_r`` and ``error_x`` are the largest relative errors of its resistance and reactance.
    """

    r0: float
    inductance: float
    capacitance: float
    dispersion: float
    section_r: np.ndarray
    section_l: np.ndarray
    error_r: float
    error_x: float


def ladder(
    line: TransmissionLine, sections: int = 6, fmin: float = 0.1e9, fmax: float = 500e9
) -> Ladder:
    """
    Fit the series impedance of a line with few R || L sections.

    Args:
        line: Line with one mode.
        sections: Number of sections.
        fmin: Lowest frequency of the fit [Hz].
        fmax: Highest frequency of the fit [Hz].
    """
    mode, f = line.modes[0], np.geomspace(fmin, fmax, 60)
    omega, c = 2 * np.pi * f, float(np.real(mode.capacitance))
    z = line.gamma(f) ** 2 / (1j * omega * c)
    x = 2 * np.pi * np.linspace(0.02, 1, 50) * fmax
    y = 1 - mode.dispersion(x / 2 / np.pi)[0] ** -2.0
    dispersion = max(float(x**2 @ y / (x**2 @ x**2)), 0.0) / float(z.imag[-1] / omega[-1])

    def impedance(p: np.ndarray) -> np.ndarray:
        q = f[:, None] / np.exp(p[1 + sections :])
        skin = (np.exp(p[1 : 1 + sections]) * (q * q + 1j * q) / (1 + q * q)).sum(1)
        series = mode.r0 + 1j * omega * np.exp(p[0]) + skin
        return series / (1 + 1j * omega * dispersion * series)

    def error(p: np.ndarray) -> np.ndarray:
        d = impedance(p) - z
        return np.r_[d.real / z.real / 0.01, d.imag / z.imag / 0.001]

    corners = np.geomspace(3 * fmin, fmax, sections)
    r = np.interp(corners, f, z.real)
    steps = np.maximum(np.diff(np.r_[mode.r0, r]), 1e-3 * r)
    start = np.log(np.r_[z.imag[-1] / omega[-1], steps, corners])
    p = least_squares(error, start, x_scale="jac", max_nfev=400).x
    fitted, r, corners = impedance(p), np.exp(p[1 : 1 + sections]), np.exp(p[1 + sections :])
    return Ladder(
        r0=float(mode.r0),
        inductance=float(np.exp(p[0])),
        capacitance=c,
        dispersion=dispersion,
        section_r=r,
        section_l=r / (2 * np.pi * corners),
        error_r=float(abs(fitted.real / z.real - 1).max()),
        error_x=float(abs(fitted.imag / z.imag - 1).max()),
    )


class Chain(NamedTuple):
    """Weights of the elements of a chain, relative to those of a cell of the line."""

    shunt: np.ndarray  # capacitors to ground, one more than cells
    series: np.ndarray  # series elements
    inductors: np.ndarray  # own inductance of the series inductors
    coupling: np.ndarray  # coupling factor of an inductor to the next one


def chain(cells: int) -> Chain:
    """
    Weights of a chain of at least 4 cells.

    A plain chain has a phase error of t²/24 with the phase per cell t [rad]. The coupling
    removes it, the end weights keep the impedance right: the S-parameter error is 0.001 at
    t = 0.38 and 0.0001 at t = 0.19.
    """
    shunt, series, mutual = np.ones(cells + 1), np.ones(cells), np.full(cells - 1, 1 / 12)
    shunt[[0, -1]], shunt[[1, -2]] = 0.5 - 0.185358, 1 + 0.185358
    series[[0, -1]], series[[1, -2]] = 1 - 0.087112, 1 + 0.087112
    mutual[[0, -1]] += 0.036491
    own = series - np.r_[0, mutual] - np.r_[mutual, 0]
    return Chain(shunt, series, own, mutual / np.sqrt(own[:-1] * own[1:]))


def subcircuit(
    line: TransmissionLine,
    length: float,
    name: str = "tline",
    *,
    fmax: float = 300e9,
    sections: int = 6,
    cells: int | None = None,
) -> str:
    """
    SPICE subcircuit ``name a b ref`` of a line.

    Args:
        line: Line with one mode.
        length: Length [µm].
        name: Name of the subcircuit.
        fmax: Highest frequency the chain has to hold for [Hz].
        sections: Number of R || L sections for the skin effect.
        cells: Number of cells, by default 20 per wavelength at fmax.

    Raises:
        NotImplementedError: The line is a coupled pair.
    """
    if line.pair_gap is not None:
        raise NotImplementedError("There is no subcircuit for a pair; use its S-parameters.")
    element = ladder(line, sections, fmax=max(fmax, 300e9))
    wavelengths = length * 1e-6 * float(line.n_eff(fmax)) * fmax / C0
    n = max(4, cells or int(np.ceil(20 * wavelengths)))
    d = length * 1e-6 / n
    weight = chain(n)
    node = ["a", *(f"n{i}" for i in range(1, n)), "b"]
    text = [
        f"* {line.signal} over {line.ground}, width {line.width:g} um, length {length:g} um",
        f"* {n} cells, holds up to {fmax / 1e9:g} GHz",
        f".subckt {name} a b ref",
    ]
    shunt = weight.shunt * element.capacitance * d
    text += [f"C{i} {node[i]} ref {c:.6e}" for i, c in enumerate(shunt)]
    for i in range(n):
        s, own = weight.series[i], weight.inductors[i]
        text += [
            f"R{i}_0 {node[i]} x{i}_0 {s * element.r0 * d:.6e}",
            f"L{i}_0 x{i}_0 x{i}_1 {own * element.inductance * d:.6e}",
        ]
        for j in range(1, sections + 1):
            ends = f"x{i}_{j} {node[i + 1] if j == sections else f'x{i}_{j + 1}'}"
            text += [
                f"R{i}_{j} {ends} {s * element.section_r[j - 1] * d:.6e}",
                f"L{i}_{j} {ends} {s * element.section_l[j - 1] * d:.6e}",
            ]
        if element.dispersion:
            text.append(f"Cd{i} {node[i]} {node[i + 1]} {element.dispersion / (s * d):.6e}")
    text += [f"K{i} L{i}_0 L{i + 1}_0 {k:.6f}" for i, k in enumerate(weight.coupling)]
    return "\n".join([*text, f".ends {name}", ""])
