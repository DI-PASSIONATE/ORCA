"""
Training data and training of the line model, only needed to change or extend it.

All data come from the field solvers of this package::

    generate_data("data.npz")
    for kind in KINDS:
        train(["data.npz"], kind, "static", "networks")
        train(["data.npz"], kind, "dispersion", "networks")
    pack("networks", "weights.npz")

The networks are small, so they are fitted with Levenberg-Marquardt on the whole data set, which
ends at a far lower error than stochastic gradient descent. Every step builds J^T J over all
parameters, which takes some seconds on a large computer.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from itertools import pairwise, product
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

import numpy as np
from scipy.linalg import get_lapack_funcs
from scipy.stats import qmc

from .cross_section import ModeName, SeriesImpedance, capacitance, cross_section, sg13g2
from .full_wave import dispersion
from .model import (
    F_REF,
    GAP,
    LAYERS,
    MARGIN,
    POLES,
    STACKUPS,
    WAVE_FREQUENCIES,
    WIDTH,
    Kind,
    approximation,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .cross_section import CrossSection, LayerStack

logger = logging.getLogger(__name__)

Part = Literal["static", "dispersion"]

KINDS: tuple[Kind, ...] = get_args(Kind)
#: Frequencies of R' and L' in the data [Hz].
FREQUENCIES = 1e9 * np.array(
    [
        *(0.01, 0.03, 0.1, 0.2, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 140),
        *(160, 180, 200, 230, 260, 300, 350, 400, 450, 500),
    ]
)
#: Hidden layers of the networks.
HIDDEN: dict[Part, tuple[int, ...]] = {"static": (64, 64, 64), "dispersion": (32, 32)}
#: Factor of the sum of squared parameters in the loss, against overfitting.
DECAY: dict[Part, float] = {"static": 1e-3, "dispersion": 1e-5}
#: Cross-sections per kind of line and pair of layers for the training and for the test.
POINTS = (200, 36)
#: Mode the field solvers have to solve for.
MODES: dict[Kind, ModeName] = {
    "microstrip": "single",
    "side_ground": "single",
    "even": "even",
    "odd": "odd",
}


class Sample(NamedTuple):
    """A cross-section of the data set; the gap of a microstrip is 0."""

    kind: Kind
    signal: int
    ground: int
    width: float
    gap: float
    margin: float
    test: bool

    def section(self, stack: LayerStack) -> CrossSection:
        """The cross-section in a layer stack."""
        return cross_section(
            stack,
            LAYERS[self.signal],
            LAYERS[self.ground],
            self.width,
            side_gap=self.gap if self.kind == "side_ground" else None,
            pair_gap=self.gap if self.kind in {"even", "odd"} else None,
            margin=self.margin,
        )


def sample_plan() -> list[Sample]:
    """
    The cross-sections of the data set, for every kind of line and pair of layers.

    Sobol points fill the range on logarithmic axes. The training points also cover its border,
    where the networks would have to extrapolate otherwise.
    """
    axis = np.linspace(0, 1, 6)
    frame = [p for p in product(axis, repeat=2) if min(p) == 0 or max(p) == 1]
    shell = [p for p in product((0, 0.5, 1), repeat=3) if p != (0.5, 0.5, 0.5)]
    pairs = [(signal, ground) for signal in range(len(LAYERS)) for ground in range(signal)]
    samples = []

    def scale(limits: tuple[float, float], x: float) -> float:
        return float(limits[0] * (limits[1] / limits[0]) ** x)

    for (i, (signal, ground)), (k, kind) in product(enumerate(pairs), enumerate(KINDS)):
        border = np.array(frame if kind == "microstrip" else shell)
        points = qmc.Sobol(border.shape[1], rng=100 * i + k).random(256)
        training = np.vstack([border, points[: POINTS[0] - len(border)]])
        for test, chosen in ((False, training), (True, points[-POINTS[1] :])):
            for x in chosen:
                width = scale(WIDTH[LAYERS[signal]], x[0])
                gap = 0.0 if kind == "microstrip" else scale(GAP[LAYERS[signal]], x[1])
                margin = scale(MARGIN, x[-1])
                if kind == "side_ground":  # the last coordinate is the width of the side ground
                    margin = gap + scale((MARGIN[0], MARGIN[1] - 30), x[-1])
                samples.append(Sample(kind, signal, ground, width, gap, margin, test))
    return samples


def solve(sample: Sample) -> dict[str, np.ndarray]:
    """
    Solve a cross-section with the field solvers.

    Returns:
        ``r`` [Ohm/m] and ``l`` [H/m] at FREQUENCIES, ``c`` [F/m] per layer stack and ``wave``:
        full-wave over quasi-static phase constant and attenuation at WAVE_FREQUENCIES with
        planar and conformal passivation, shape (2, 2, 6).
    """
    mode = MODES[sample.kind]
    stacks = {
        "IHP": sg13g2("IHP"),
        "passi3D": sg13g2("passi3D"),
        "planar": sg13g2("planar"),
        "nosub": sg13g2("planar", silicon=False),
    }
    impedance = SeriesImpedance(sample.section(stacks["IHP"]), mode)(FREQUENCIES)
    wave = [
        dispersion(sample.section(sg13g2(name, silicon=False)), WAVE_FREQUENCIES, mode)[0]
        for name in ("planar", "IHP")
    ]
    return {
        "r": impedance.real,
        "l": impedance.imag / (2 * np.pi * FREQUENCIES),
        "c": np.array([capacitance(sample.section(stacks[name]), mode) for name in STACKUPS]),
        "wave": np.array(wave),
    }


def generate_data(path: str, processes: int | None = None, share: slice = slice(None)) -> None:
    """
    Solve the cross-sections of :func:`sample_plan` and save them, about 100 core hours for all.

    Call it under ``if __name__ == "__main__":``, its processes start afresh.

    Args:
        path: File to write (``.npz``).
        processes: Number of processes, None for one per core.
        share: Which cross-sections to solve, to spread the work over several computers:
            ``slice(k, None, n)`` on computer k of n. :func:`train` reads all their files.
    """
    samples = sample_plan()[share]
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, "1"))  # the processes inherit it: one core each
    results = []
    try:
        with multiprocessing.get_context("spawn").Pool(processes) as pool:
            for i, result in enumerate(pool.imap(solve, samples)):
                results.append(result)
                if i % 200 == 0:
                    logger.info("Solved %d of %d cross-sections.", i + 1, len(samples))
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
    data: dict[str, Any] = {
        name: np.array([result[name] for result in results]) for name in results[0]
    }
    data["kind"] = np.array([KINDS.index(sample.kind) for sample in samples])
    for k, name in enumerate(Sample._fields[1:], start=1):
        data[name] = np.array([sample[k] for sample in samples])
    np.savez_compressed(path, **data)


class Network:
    """
    Network with SiLU activation and linear output.

    All parameters are one vector: layer by layer its weight matrix with the bias as an extra
    column, row by row.
    """

    def __init__(self, sizes: Sequence[int], seed: int = 0):
        self.sizes = tuple(sizes)
        self.parameters = np.zeros(sum((a + 1) * b for a, b in pairwise(self.sizes)))
        rng = np.random.default_rng(seed)
        # the output layer starts at 0, which is the approximation the network corrects
        for weight, _ in self.layers()[:-1]:
            weight[:] = 1.3 / np.sqrt(weight.shape[1]) * rng.standard_normal(weight.shape)

    def slices(self) -> list[slice]:
        """Where the layers are in the vector."""
        ends = np.cumsum([(a + 1) * b for a, b in pairwise(self.sizes)])
        return [slice(int(i), int(j)) for i, j in pairwise([0, *ends])]

    def layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Weight matrix and bias of every layer, views of the vector."""
        matrices = [
            self.parameters[part].reshape(b, a + 1)
            for part, (a, b) in zip(self.slices(), pairwise(self.sizes), strict=True)
        ]
        return [(matrix[:, :-1], matrix[:, -1]) for matrix in matrices]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Output, input of every layer and slope of every activation."""
        inputs, slopes, layers = [x], [], self.layers()
        for weight, bias in layers[:-1]:
            z = inputs[-1] @ weight.T + bias
            sigmoid = 1 / (1 + np.exp(-z))
            inputs.append(z * sigmoid)
            slopes.append(sigmoid * (1 + z * (1 - sigmoid)))
        weight, bias = layers[-1]
        return inputs[-1] @ weight.T + bias, inputs, slopes


class Target:
    """What a network has to reproduce, one row of features per case."""

    features: np.ndarray
    outputs: int

    def errors(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Weighted errors of the network outputs y.

        Returns:
            Errors, shape (cases, m), whose sum of squares is the loss, and their
            derivative with respect to the outputs, shape (cases, m, outputs).
        """
        raise NotImplementedError

    def report(self, y: np.ndarray) -> dict[str, np.ndarray]:
        """Relative errors of the quantities of the line."""
        raise NotImplementedError


class StaticTarget(Target):
    """
    R', L' and C' of the field solver.

    The loss is 1 for errors of 0.01 % in L' and C' and of 0.1 % in R'. L' and C' weigh more since
    they set the phase and the impedance. An error of L' counts by the share of the reactance in
    the series impedance, frequencies below 1 GHz count little.
    """

    outputs = 1 + len(STACKUPS) + len(POLES)

    def __init__(self, data: dict[str, np.ndarray], kind: Kind):
        base = approximation(kind, *(data[name] for name in Sample._fields[1:6]))
        self.features, self.base = base.features, base
        self.r, self.l, self.c = data["r"], data["l"], data["c"]
        reactance = 2 * np.pi * FREQUENCIES * self.l
        self.share = reactance / np.hypot(self.r, reactance)
        x = FREQUENCIES[:, None] / POLES
        self.skin_r = x * x / (1 + x * x)
        self.skin_l = 1 / (1 + x * x) / (2 * np.pi * POLES)
        weight = np.where(FREQUENCIES >= 1e9, 1.0, 0.1)
        self.weight = np.sqrt(weight / len(FREQUENCIES) / len(self.features))

    def _deviation(self, y: np.ndarray) -> tuple[np.ndarray, ...]:
        """Logarithmic errors of R', L' and C', then the elements and totals behind them."""
        inductance = (self.base.inductance * np.exp(y[:, 0]))[:, None]
        resistances = self.base.resistances * np.exp(y[:, 1 + len(STACKUPS) :])
        r = self.base.dc[:, None] + resistances @ self.skin_r.T
        total = inductance + resistances @ self.skin_l.T
        log_c = y[:, 1 : 1 + len(STACKUPS)] + np.log(self.base.capacitance[:, None])
        e_r, e_l = np.log(r / self.r), np.log(total / self.l)
        return e_r, e_l, log_c - np.log(self.c), inductance, resistances, r, total

    def errors(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e_r, e_l, e_c, inductance, resistances, r, total = self._deviation(y)
        n, stacks = len(FREQUENCIES), len(STACKUPS)
        w_r, w_l = self.weight / 1e-3, self.weight / 1e-4 * self.share
        w_c = 1e4 / np.sqrt(stacks * len(self.features))
        derivative = np.zeros((len(y), 2 * n + stacks, self.outputs))
        skin = resistances[:, None]
        derivative[:, :n, 1 + stacks :] = skin * self.skin_r * (w_r / r)[..., None]
        derivative[:, n : 2 * n, 1 + stacks :] = skin * self.skin_l * (w_l / total)[..., None]
        derivative[:, n : 2 * n, 0] = inductance * w_l / total
        derivative[:, 2 * n :, 1 : 1 + stacks] = w_c * np.eye(stacks)
        return np.c_[e_r * w_r, e_l * w_l, e_c * w_c], derivative

    def report(self, y: np.ndarray) -> dict[str, np.ndarray]:
        return dict(zip("rlc", self._deviation(y)[:3], strict=True))


class DispersionTarget(Target):
    """
    Full-wave over quasi-static phase constant and attenuation, both passivations.

    The loss is 1 for errors of 0.01 % of the phase constant and 0.1 % of the attenuation.
    """

    outputs = 12
    scales = ((0.003, 0.01, 1e-4), (0.01, 0.03, 1e-3))

    def __init__(self, data: dict[str, np.ndarray], kind: Kind):
        base = approximation(kind, *(data[name] for name in Sample._fields[1:6]))
        self.features = base.features
        self.wave = data["wave"] - 1  # case, passivation, phase or loss, frequency

    def _terms(self, y: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Correction of phase (j = 0) or loss (j = 1), its denominator and raw parameter c."""
        q, y = WAVE_FREQUENCIES / F_REF, y.reshape(-1, 2, 2, 3)[:, :, j]
        (scale_a, scale_b, _), c = self.scales[j], y[..., 2:]
        below = 1 + np.logaddexp(0, c) * q
        return (scale_a * y[..., :1] * q + scale_b * y[..., 1:2] * q * q) / below, below, c

    def errors(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = WAVE_FREQUENCIES / F_REF
        errors = np.empty_like(self.wave)
        derivative = np.zeros((*self.wave.shape, 2, 2, 3))
        for j, (scale_a, scale_b, unit) in enumerate(self.scales):
            weight = 1 / np.sqrt(2 * len(q) * len(self.features)) / unit
            value, below, c = self._terms(y, j)
            errors[:, :, j] = weight * (value - self.wave[:, :, j])
            slopes = scale_a * q / below, scale_b * q * q / below, -value * q / below
            for p in range(2):
                for k, slope in enumerate(slopes):
                    inner = 1 / (1 + np.exp(-c[:, p])) if k == 2 else 1.0
                    derivative[:, p, j, :, p, j, k] = weight * slope[:, p] * inner
        return errors.reshape(len(y), -1), derivative.reshape(len(y), -1, self.outputs)

    def report(self, y: np.ndarray) -> dict[str, np.ndarray]:
        names = ("phase", "loss")
        return {name: self._terms(y, j)[0] - self.wave[:, :, j] for j, name in enumerate(names)}


def _loss(network: Network, target: Target) -> float:
    return float((target.errors(network.forward(target.features)[0])[0] ** 2).sum())


def normal_equations(network: Network, target: Target) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Loss, J^T e and the lower triangle of J^T J for all parameters of the network.

    The derivative with respect to the parameters of a layer is an outer product per case: errors
    by the sums the layer computes, times its inputs. So a block of J^T J is one matrix product
    of the cases, and J itself, 20 times as much work, is never needed.
    """
    y, inputs, slopes = network.forward(target.features)
    errors, derivative = target.errors(y)
    transposed = derivative.transpose(0, 2, 1)
    square, slope = transposed @ derivative, (transposed @ errors[..., None])[..., 0]
    layers, slices, cases = network.layers(), network.slices(), len(y)
    inputs = [np.c_[x, np.ones(cases)] for x in inputs]
    # derivative of the outputs with respect to the sums of every layer, from the last one back
    back = [np.broadcast_to(np.eye(target.outputs), square.shape)]
    for (weight, _), activation in zip(layers[:0:-1], slopes[::-1], strict=True):
        back.append((back[-1] @ weight) * activation[:, None])
    back.reverse()
    gradient = np.empty(len(network.parameters))
    matrix = np.zeros((len(gradient), len(gradient)), order="F")
    for i, row in enumerate(slices):
        left = back[i].transpose(0, 2, 1)
        gradient[row] = ((left @ slope[..., None])[..., 0].T @ inputs[i]).ravel()
        left = left @ square
        for j, column in enumerate(slices[: i + 1]):
            sums = left @ back[j]
            pairs = inputs[i][:, :, None] * inputs[j][:, None]
            block = sums.reshape(cases, -1).T @ pairs.reshape(cases, -1)
            block = block.reshape(*sums.shape[1:], *pairs.shape[1:]).transpose(0, 2, 1, 3)
            matrix[row, column] = block.reshape(row.stop - row.start, -1)
    return float((errors**2).sum()), gradient, matrix


def levenberg_marquardt(
    network: Network,
    target: Target,
    *,
    decay: float = 0.0,
    steps: int = 200,
    progress: Callable[[int, float], None] | None = None,
) -> None:
    """
    Fit the parameters of a network, which are changed in place.

    The damping follows Nielsen: a step that does what the linear model promises lowers it to a
    third, a failed step raises it. The fit also ends when 60 steps improve the loss by less than
    0.2 %.

    Args:
        network: Network to fit.
        target: What it has to reproduce.
        decay: Factor of the sum of squared parameters in the loss.
        steps: Maximum number of steps.
        progress: Called with the number of the step and the loss after every step.
    """
    potrf, potrs = get_lapack_funcs(("potrf", "potrs"), (network.parameters,))
    damping, growth, history = 0.0, 2.0, []
    for step in range(steps):
        start = network.parameters.copy()
        loss, gradient, matrix = normal_equations(network, target)
        loss, gradient = loss + decay * (start @ start), gradient + decay * start
        diagonal = np.diagonal(matrix) + decay
        damping = damping or 1e-3 * diagonal.max()
        while True:
            system = matrix.copy(order="F")
            system[np.diag_indices(len(system))] = diagonal + damping
            factor, failed = potrf(system, lower=1, overwrite_a=1, clean=0)
            if not failed:
                change = potrs(factor, -gradient, lower=1)[0]
                network.parameters[:] = start + change
                new = _loss(network, target) + decay * (network.parameters @ network.parameters)
                gain = (loss - new) / (change @ (damping * change - gradient))
                if gain > 0:
                    damping, growth = damping * max(1 / 3, 1 - (2 * gain - 1) ** 3), 2.0
                    break
            damping, growth = damping * growth, growth * 2
            if damping > 1e30:
                network.parameters[:] = start
                return
        history.append(new)
        if progress is not None:
            progress(step, float(new))
        if step > 100 and history[-60] < 1.002 * new:
            return


def train(
    data: Sequence[str], kind: Kind, part: Part, folder: str, steps: int = 200
) -> dict[str, float]:
    """
    Train one of the eight networks and save it.

    Args:
        data: Files of :func:`generate_data`.
        kind: Kind of line.
        part: ``static`` for R', L' and C' or ``dispersion`` for the full-wave correction.
        folder: Where to save the network; it is written every 20 steps.
        steps: Maximum number of steps.

    Returns:
        99th percentile of the relative errors on the test set.
    """
    files = [np.load(path) for path in data]
    values = {name: np.concatenate([file[name] for file in files]) for name in files[0].files}
    values = {name: value[values["kind"] == KINDS.index(kind)] for name, value in values.items()}
    make = StaticTarget if part == "static" else DispersionTarget
    training, test = (
        make({name: value[values["test"] == flag] for name, value in values.items()}, kind)
        for flag in (False, True)
    )
    network = Network((training.features.shape[1], *HIDDEN[part], make.outputs))
    name = kind if part == "static" else f"{kind}.dispersion"
    os.makedirs(folder, exist_ok=True)

    def save() -> None:
        arrays = {}
        for i, (weight, bias) in enumerate(network.layers()):
            arrays |= {f"{name}.{i}.weight": weight, f"{name}.{i}.bias": bias}
        np.savez(os.path.join(folder, f"{name}.npz"), **arrays)

    def progress(step: int, loss: float) -> None:
        if step % 20 == 0:
            save()
            logger.info("%s, step %d: loss %.4g, test %.4g", name, step, loss, _loss(network, test))

    levenberg_marquardt(network, training, decay=DECAY[part], steps=steps, progress=progress)
    save()
    errors = test.report(network.forward(test.features)[0])
    return {key: float(np.quantile(abs(error), 0.99)) for key, error in errors.items()}


def pack(folder: str, path: str) -> None:
    """Combine the eight networks of a folder to the ``weights.npz`` of the package."""
    arrays = {}
    for kind in KINDS:
        for name in (kind, f"{kind}.dispersion"):
            with np.load(os.path.join(folder, f"{name}.npz")) as network:
                arrays |= {key: network[key].astype(np.float32) for key in network.files}
    np.savez_compressed(path, **arrays)
