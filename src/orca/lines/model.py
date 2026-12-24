"""
Transmission-line model for IHP SG13G2 with selectable signal and ground layer.

Two small neural networks per kind of line predict positive R', L' and C' and the deviation from
the quasi-static field at high frequency (dispersion). The S-parameters follow from the line
equations, so the length enters exactly and every line is passive and reciprocal, also outside of
the training data::

    line = TransmissionLine("TopMetal2", "Metal5", width=8.0)  # microstrip over a wide ground
    line = TransmissionLine("TopMetal2", "Metal5", width=8.0, margin=20.0)  # narrow ground
    line = TransmissionLine("TopMetal1", "Metal3", width=4.0, side_gap=5.0)  # ground on both sides
    line = TransmissionLine("TopMetal2", "Metal5", width=5.0, pair_gap=4.0)  # coupled pair

    line.z0(f), line.n_eff(f), line.loss(f)  # Ohm, 1 and dB/mm, f in Hz
    line.network(f, length=200.0)  # skrf.Network from 0 Hz on, length in µm
    line.spice(length=200.0)  # subcircuit for ngspice and Xyce

``source="solver"`` solves the cross-section with the field solvers instead, some 20 s per line.
With an own :class:`~.cross_section.LayerStack` they also solve lines of another chip process.
"""

from __future__ import annotations

import os
from functools import cache
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

from .cross_section import C0, MU0, LayerStack, cross_section, sg13g2

if TYPE_CHECKING:
    import skrf as rf

    from .cross_section import CrossSection, ModeName

Kind = Literal["microstrip", "side_ground", "even", "odd"]
Stackup = Literal["IHP", "passi3D", "planar", "nosub"]

#: Metals from bottom to top; the index is the layer number of the exported ONNX models.
LAYERS = tuple(sg13g2().metals)
#: Bottom [µm], thickness [µm] and conductivity [S/m] of LAYERS.
METAL = np.array(list(sg13g2().metals.values()))
#: Trained range of the line width per signal layer [µm]; Metal1 is a ground layer only.
WIDTH = {name: (0.2, 20.0) for name in LAYERS[1:5]} | {
    "TopMetal1": (1.64, 30.0),
    "TopMetal2": (2.0, 30.0),
}
#: Trained range of the side gap and of the gap of a pair per signal layer [µm].
GAP = {name: (0.21, 20.0) for name in LAYERS[1:5]} | {
    "TopMetal1": (1.64, 30.0),
    "TopMetal2": (2.0, 30.0),
}
#: Trained range of the ground plane beside the line [µm]; a wider one changes nothing any more.
MARGIN = (5.0, 200.0)
#: Layer stacks the networks know, in the order of their capacitance outputs.
STACKUPS: tuple[Stackup, ...] = ("IHP", "passi3D", "planar", "nosub")
#: Frequency that normalizes the dispersion terms [Hz].
F_REF = 500e9
#: Frequencies of the full-wave solutions behind the dispersion terms [Hz].
WAVE_FREQUENCIES = 1e9 * np.array([60, 100, 200, 300, 400, 500])
#: Corner frequencies of the R-L branches that describe the skin effect [Hz].
POLES = np.geomspace(0.05, 3000, 16) * 1e9


class Approximation(NamedTuple):
    """Network inputs and the simple formulas the networks correct, one row per line."""

    features: np.ndarray
    inductance: np.ndarray  # H/m
    capacitance: np.ndarray  # F/m
    resistances: np.ndarray  # Ohm/m, one per pole
    dc: np.ndarray  # Ohm/m at 0 Hz, exact


def approximation(
    kind: Kind,
    signal: np.ndarray,
    ground: np.ndarray,
    width: np.ndarray,
    gap: np.ndarray,
    margin: np.ndarray,
) -> Approximation:
    """
    Network inputs and first approximation: Hammerstad-Jensen for L' and C', skin effect for R'.

    Args:
        kind: Kind of line.
        signal: Index of the signal layer in LAYERS, one per line like all arguments below.
        ground: Index of the ground layer.
        width: Line width [µm].
        gap: Side gap or gap of the pair [µm]; ignored for ``microstrip``.
        margin: Ground plane beside the line [µm].
    """
    z, thickness, sigma = METAL[signal].T
    ground_z, ground_thickness, ground_sigma = METAL[ground].T
    height = z - ground_z - ground_thickness
    distance = np.full_like(width, 30.0) if kind == "microstrip" else gap
    reach = margin - gap if kind == "side_ground" else margin  # width of the side ground
    log_w, log_g, log_r, log_h = (np.log(v) for v in (width, distance, reach, height))
    features = np.c_[
        np.eye(len(LAYERS))[signal],
        np.eye(len(LAYERS))[ground],
        (log_w - 1) / 1.5,
        (log_w - log_h) / 1.5,
        (log_g - 1) / 1.5,
        (log_g - log_h) / 1.5,
        log_h - 1,
        2 * np.log1p(height / distance) - 1,
        (log_r - 3.4) / 1.1,
        (log_r - log_h - 2.4) / 1.4,
        3 * np.log1p(height / reach) - 0.5,
    ]
    u = width / height
    f_u = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    z_air = 59.96 * np.log(f_u / u + np.sqrt(1 + (2 / u) ** 2))
    surface = np.sqrt(np.pi * MU0 * POLES / sigma[:, None])
    # 0 Hz: the line in series with everything that carries the return current
    dc = 1 / (sigma * width * thickness)
    if kind == "even":
        dc = dc + 1 / (ground_sigma * ground_thickness * (gap / 2 + width + margin))
    elif kind != "odd":
        plane = ground_sigma * ground_thickness * (width + 2 * margin)
        side = 2 * sigma * thickness * reach if kind == "side_ground" else 0.0
        dc = dc + 1 / (plane + side)
    return Approximation(
        features,
        z_air / C0,
        3.9 / (C0 * z_air),
        surface / (2e-6 * (width + thickness)[:, None]),
        dc * 1e12,
    )


@cache
def weights() -> dict[str, np.ndarray]:
    """Weights of all networks."""
    with np.load(os.path.join(os.path.dirname(__file__), "weights.npz")) as data:
        return {name: data[name].astype(float) for name in data.files}


def evaluate(name: str, x: np.ndarray) -> np.ndarray:
    """Output of a network (SiLU activation, linear output) for the rows of x."""
    parameters, layer = weights(), 0
    while f"{name}.{layer}.weight" in parameters:
        if layer:
            x = x / (1 + np.exp(-x))
        x = x @ parameters[f"{name}.{layer}.weight"].T + parameters[f"{name}.{layer}.bias"]
        layer += 1
    return x


class Mode:
    """
    One mode of a line: series impedance and capacitance per metre plus the dispersion.

    Dispersion multiplies the phase constant and the attenuation each by
    1 + (a q + b q²) / (1 + c q) with q = f / F_REF and c >= 0.

    Attributes:
        r0: Series resistance at 0 Hz [Ohm/m].
        capacitance: C' [F/m], complex with a lossy dielectric.
        terms: (a, b, c) of the phase constant and of the attenuation.
    """

    r0: float
    capacitance: complex
    terms: tuple[tuple[float, float, float], tuple[float, float, float]]

    def quasi_static(self, f: np.ndarray) -> np.ndarray:
        """Quasi-static series impedance [Ohm/m]."""
        raise NotImplementedError

    def dispersion(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Factors on the phase constant and on the attenuation."""
        q = f / F_REF
        phase, loss = (1 + (a * q + b * q * q) / (1 + c * q) for a, b, c in self.terms)
        return phase, loss

    def immittance(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Series impedance [Ohm/m] and shunt admittance [S/m] including dispersion."""
        f = np.asarray(f, float)
        z, y = self.quasi_static(f), 2j * np.pi * f * self.capacitance
        phase, loss = self.dispersion(f)
        gamma, y = np.sqrt(z * y), y * phase
        squared = (loss * gamma.real + 1j * phase * gamma.imag) ** 2
        return np.where(f > 0, squared / np.where(f > 0, y, 1), z), y


class NetworkMode(Mode):
    """Mode from the trained networks."""

    def __init__(
        self,
        kind: Kind,
        signal: int,
        ground: int,
        width: float,
        gap: float,
        margin: float,
        stackup: Stackup,
    ):
        base = approximation(
            kind,
            np.array([signal]),
            np.array([ground]),
            np.array([width]),
            np.array([gap]),
            np.array([margin]),
        )
        static = evaluate(kind, base.features)[0]
        self.r0 = float(base.dc[0])
        self.inductance = float(base.inductance[0] * np.exp(static[0]))
        permittivity = np.exp(static[1 + STACKUPS.index(stackup)])
        self.capacitance = float(base.capacitance[0] * permittivity)
        self.resistances = base.resistances[0] * np.exp(static[1 + len(STACKUPS) :])
        wave = evaluate(f"{kind}.dispersion", base.features)[0]
        # two sets of outputs: planar and conformal passivation
        a, b, c, d, e, g = wave[6:] if stackup in {"IHP", "passi3D"} else wave[:6]
        self.terms = (
            (0.003 * a, 0.01 * b, np.logaddexp(0, c)),
            (0.01 * d, 0.03 * e, np.logaddexp(0, g)),
        )

    def quasi_static(self, f: np.ndarray) -> np.ndarray:
        x = f[..., None] / POLES
        skin = (self.resistances * (x * x + 1j * x) / (1 + x * x)).sum(-1)
        return self.r0 + 2j * np.pi * f * self.inductance + skin


class SolverMode(Mode):
    """
    Mode from the 2-D field solvers.

    Args:
        section: Cross-section.
        mode: ``single``, ``even`` or ``odd``.
        section_wave: Cross-section for the full-wave solution, None leaves dispersion out.
    """

    def __init__(self, section: CrossSection, mode: ModeName, section_wave: CrossSection | None):
        from .cross_section import SeriesImpedance, capacitance, dc_resistance

        self._impedance = SeriesImpedance(section, mode)
        self.capacitance = capacitance(section, mode)
        self.r0 = dc_resistance(section, mode)
        self.terms = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if section_wave is not None:
            from .full_wave import dispersion

            phase, loss = dispersion(section_wave, WAVE_FREQUENCIES, mode)[0]
            q = WAVE_FREQUENCIES / F_REF
            self.terms = (_fit_terms(q, phase - 1), _fit_terms(q, loss - 1))

    def quasi_static(self, f: np.ndarray) -> np.ndarray:
        return self._impedance(f.ravel()).reshape(f.shape)


def _fit_terms(q: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Find a, b and c >= 0 with (a q + b q²) / (1 + c q) closest to y."""
    best, terms = np.inf, (0.0, 0.0, 0.0)
    for c in np.r_[0, np.geomspace(0.01, 30, 200)]:
        x = np.c_[q, q * q] / (1 + c * q)[:, None]
        k = np.linalg.lstsq(x, y, rcond=None)[0]
        error = ((x @ k - y) ** 2).sum()
        if error < best:
            best, terms = error, (float(k[0]), float(k[1]), float(c))
    return terms


class TransmissionLine:
    """
    A line of constant cross-section over a ground plane.

    A pair has two modes, 0 even and 1 odd, with values per line; all other lines have one.

    Args:
        signal: Layer of the line, ``Metal2`` to ``TopMetal2``.
        ground: Layer of the ground plane, below the signal layer.
        width: Line width [µm].
        side_gap: Gap to a ground on both sides in the signal layer [µm]. It reaches to the edge
            of the ground plane and is tied to it with vias.
        pair_gap: Gap between two equal coupled lines [µm].
        margin: Ground plane beside the outer edge of the line [µm], None for a wide one.
        stackup: ``IHP`` (process specification), ``passi3D`` (conformal stack of gds2palace),
            ``planar`` (``SG13G2_200um.xml``) or ``nosub`` (planar without silicon).
        source: ``net`` for the trained networks or ``solver`` for the 2-D field solvers.
        stack: Own layer stack; implies the solver, ``signal`` and ``ground`` are its layers.
        dispersion: False leaves out the full-wave correction (quasi-static line).

    Raises:
        ValueError: Unknown layers or a dimension outside of the trained range.
    """

    def __init__(
        self,
        signal: str,
        ground: str,
        width: float,
        *,
        side_gap: float | None = None,
        pair_gap: float | None = None,
        margin: float | None = None,
        stackup: Stackup = "IHP",
        source: Literal["net", "solver"] = "net",
        stack: LayerStack | None = None,
        dispersion: bool = True,
    ):
        if side_gap is not None and pair_gap is not None:
            raise ValueError("side_gap and pair_gap cannot be combined.")
        if stackup not in STACKUPS:
            raise ValueError(f"Unknown stackup {stackup!r}, choose from {', '.join(STACKUPS)}.")
        self.signal, self.ground, self.width = signal, ground, float(width)
        self.side_gap, self.pair_gap = side_gap, pair_gap
        self.margin = MARGIN[1] if margin is None else float(margin)
        if side_gap is not None and self.margin < side_gap + MARGIN[0] - 1e-9:
            raise ValueError(
                f"A margin of {self.margin:g} µm leaves less than {MARGIN[0]:g} µm of side ground "
                f"behind the gap of {side_gap:g} µm."
            )
        self.modes: list[Mode]
        if stack is not None or source == "solver":
            self.modes = self._solve(stack, stackup, dispersion)
        else:
            self.modes = self._predict(stackup)
            if not dispersion:
                for mode in self.modes:
                    mode.terms = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def _predict(self, stackup: Stackup) -> list[Mode]:
        for layer in (self.signal, self.ground):
            if layer not in LAYERS:
                raise ValueError(f"Unknown layer {layer!r}, choose from {', '.join(LAYERS)}.")
        signal, ground = LAYERS.index(self.signal), LAYERS.index(self.ground)
        if ground >= signal:
            raise ValueError(f"The ground layer {self.ground} is not below {self.signal}.")
        gap = self.side_gap if self.pair_gap is None else self.pair_gap
        limits = {
            "width": (self.width, WIDTH[self.signal]),
            "gap": (gap, GAP[self.signal]),
            "margin": (self.margin, (MARGIN[0], np.inf)),
        }
        for name, (value, (low, high)) in limits.items():
            if value is not None and not low - 1e-9 <= value <= high + 1e-9:
                raise ValueError(
                    f"The {name} of {value:g} µm is outside of the trained range {low:g} to "
                    f"{high:g} µm of {self.signal}; use source='solver'."
                )
        kinds: tuple[Kind, ...] = ("microstrip",) if gap is None else ("side_ground",)
        if self.pair_gap is not None:
            kinds = ("even", "odd")
        margin = min(self.margin, MARGIN[1])
        return [
            NetworkMode(kind, signal, ground, self.width, gap or 0.0, margin, stackup)
            for kind in kinds
        ]

    def _solve(self, stack: LayerStack | None, stackup: Stackup, dispersion: bool) -> list[Mode]:
        passivation = "planar" if stackup == "nosub" else stackup
        # The full-wave solution leaves the silicon out: beside a narrow ground plane the line
        # would radiate into it, which no longer is a property of the line alone
        section, section_wave = (
            cross_section(
                stack or sg13g2(passivation, silicon=silicon),
                self.signal,
                self.ground,
                self.width,
                side_gap=self.side_gap,
                pair_gap=self.pair_gap,
                margin=self.margin,
            )
            for silicon in (stackup != "nosub", False)
        )
        modes: tuple[ModeName, ...] = ("single",) if self.pair_gap is None else ("even", "odd")
        return [SolverMode(section, m, section_wave if dispersion else None) for m in modes]

    def gamma(self, f: np.ndarray | float, mode: int = 0) -> np.ndarray:
        """Propagation constant [1/m]."""
        z, y = self.modes[mode].immittance(np.asarray(f, float))
        return np.sqrt(z * y)

    def z0(self, f: np.ndarray | float, mode: int = 0) -> np.ndarray:
        """Characteristic impedance [Ohm]."""
        z, y = self.modes[mode].immittance(np.asarray(f, float))
        return np.sqrt(z / y)

    def n_eff(self, f: np.ndarray | float, mode: int = 0) -> np.ndarray:
        """Effective index: phase constant over that of free space."""
        return self.gamma(f, mode).imag * C0 / (2 * np.pi * np.asarray(f, float))

    def loss(self, f: np.ndarray | float, mode: int = 0) -> np.ndarray:
        """Attenuation [dB/mm]."""
        return self.gamma(f, mode).real * 20 / np.log(10) * 1e-3

    def s(self, f: np.ndarray | float, length: float, z_ref: float = 50.0) -> np.ndarray:
        """
        S-parameters of a piece of line.

        Args:
            f: Frequencies [Hz], 0 Hz included.
            length: Length [µm].
            z_ref: Reference impedance [Ohm].

        Returns:
            Shape (n, 2, 2). For a pair (n, 4, 4) with ports 1 and 2 at the near end of line A
            and B, ports 3 and 4 at the far end.
        """
        f = np.atleast_1d(np.asarray(f, float))
        meters = length * 1e-6
        two_ports = []
        for mode in self.modes:
            z, y = mode.immittance(f)
            t = np.sqrt(z * y) * meters
            ratio = np.where(abs(t) < 1e-4, 1 + t * t / 6, np.sinh(t) / np.where(t == 0, 1, t))
            b, c = z * meters * ratio / z_ref, y * meters * ratio * z_ref
            total = 2 * np.cosh(t) + b + c
            reflection, transmission = (b - c) / total, 2 / total
            matrix = np.array([[reflection, transmission], [transmission, reflection]])
            two_ports.append(np.moveaxis(matrix, 2, 0))
        if len(two_ports) == 1:
            return two_ports[0]
        even, odd = two_ports
        s = np.zeros((len(f), 4, 4), complex)
        s[:, 0::2, 0::2] = s[:, 1::2, 1::2] = (even + odd) / 2
        s[:, 0::2, 1::2] = s[:, 1::2, 0::2] = (even - odd) / 2
        return s

    def network(self, f: np.ndarray | float, length: float, z_ref: float = 50.0) -> rf.Network:
        """The S-parameters of :meth:`s` as a ``skrf.Network``."""
        import skrf as rf

        frequency = rf.Frequency.from_f(np.atleast_1d(f), unit="hz")
        return rf.Network(frequency=frequency, s=self.s(f, length, z_ref), z0=z_ref)

    def spice(self, length: float, name: str = "tline", fmax: float = 300e9) -> str:
        """
        Subcircuit ``name a b ref`` of R, L, C and coupled L for ngspice and Xyce.

        Args:
            length: Length [µm].
            name: Name of the subcircuit.
            fmax: Highest frequency the chain has to hold for [Hz].

        Raises:
            NotImplementedError: The line is a coupled pair.
        """
        from .netlist import subcircuit

        return subcircuit(self, length, name, fmax=fmax)


def width_for(
    impedance: float,
    signal: str,
    ground: str,
    f: float = 100e9,
    *,
    side_gap: float | None = None,
    pair_gap: float | None = None,
    margin: float | None = None,
    stackup: Stackup = "IHP",
) -> float:
    """
    Width [µm] of the line with the given characteristic impedance.

    Args:
        impedance: Real part of the characteristic impedance [Ohm]; for a pair that of the odd
            mode, which is half of the differential impedance.
        signal: Layer of the line.
        ground: Layer of the ground plane.
        f: Frequency [Hz].
        side_gap: See :class:`TransmissionLine`, like the remaining arguments.
        pair_gap: Gap of the pair [µm].
        margin: Ground plane beside the line [µm].
        stackup: Layer stack.

    Raises:
        ValueError: No width of the trained range has this impedance.
    """

    def at(width: float) -> float:
        line = TransmissionLine(
            signal,
            ground,
            width,
            side_gap=side_gap,
            pair_gap=pair_gap,
            margin=margin,
            stackup=stackup,
        )
        return float(line.z0(f, len(line.modes) - 1).real)

    if signal not in WIDTH:
        raise ValueError(f"No line in the layer {signal!r}, choose from {', '.join(WIDTH)}.")
    low, high = WIDTH[signal]
    if not at(high) <= impedance <= at(low):
        raise ValueError(
            f"{impedance:g} Ohm is out of reach: {signal} over {ground} has {at(high):.1f} to "
            f"{at(low):.1f} Ohm."
        )
    for _ in range(40):
        middle = float(np.sqrt(low * high))
        low, high = (middle, high) if at(middle) > impedance else (low, middle)
    return float(np.sqrt(low * high))
