"""
ONNX files of the line model with ORCA's interface, for COBRA and other optimizers.

Every input is a column of shape (N, 1): ``width``, ``gap`` (not for the microstrip), ``margin``
and ``length`` in µm, ``signal_layer`` and ``ground_layer`` as index in :data:`~.model.LAYERS`
(0 is Metal1, 6 is TopMetal2) and ``frequency`` in Hz. The outputs are ``S11_real``,
``S11_imag``, ``S12_real``, ... at 50 Ohm. A pair has ports 1 and 2 at the near end of line A and
B, ports 3 and 4 at the far end. The layer stack is ``IHP``.

The graph contains the networks and the line equations, so its S-matrices are passive and
reciprocal like those of :class:`~.model.TransmissionLine`.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import numpy as np
import onnx
import torch
from torch import nn

from .cross_section import C0, MU0
from .model import GAP, LAYERS, MARGIN, METAL, POLES, WIDTH, weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .model import Kind

#: File name without extension to the modes of the line.
MODELS: dict[str, tuple[Kind, ...]] = {
    "sg13g2_microstrip": ("microstrip",),
    "sg13g2_side_ground": ("side_ground",),
    "sg13g2_coupled_pair": ("even", "odd"),
}


def _network(name: str) -> nn.Sequential:
    """A trained network as a torch module."""
    parameters, modules = weights(), []
    layer = 0
    while f"{name}.{layer}.weight" in parameters:
        weight = torch.tensor(parameters[f"{name}.{layer}.weight"], dtype=torch.float32)
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data = weight
        bias = parameters[f"{name}.{layer}.bias"]
        linear.bias.data = torch.tensor(bias, dtype=torch.float32)
        modules += [linear, nn.SiLU()]
        layer += 1
    return nn.Sequential(*modules[:-1])


class LineModule(nn.Module):
    """
    Immittance of one kind of line, the counterpart of :class:`~.model.NetworkMode`.

    Real arithmetic only, since ONNX has no complex numbers, and frequencies in GHz to stay
    within single precision.
    """

    metal: torch.Tensor
    poles: torch.Tensor

    def __init__(self, kind: Kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("metal", torch.tensor(METAL, dtype=torch.float32))
        self.register_buffer("poles", torch.tensor(POLES / 1e9, dtype=torch.float32))
        self.static = _network(kind)
        self.wave = _network(f"{kind}.dispersion")

    def forward(
        self,
        signal: torch.Tensor,
        ground: torch.Tensor,
        width: torch.Tensor,
        gap: torch.Tensor,
        margin: torch.Tensor,
        f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Real and imaginary part of the series impedance [Ohm/m], susceptance [S/m]."""
        z, thickness, sigma = self.metal[signal].unbind(1)
        ground_z, ground_thickness, ground_sigma = self.metal[ground].unbind(1)
        height = z - ground_z - ground_thickness
        distance = torch.full_like(width, 30.0) if self.kind == "microstrip" else gap
        reach = margin - gap if self.kind == "side_ground" else margin
        log_w, log_g = torch.log(width), torch.log(distance)
        log_r, log_h = torch.log(reach), torch.log(height)
        continuous = [
            (log_w - 1) / 1.5,
            (log_w - log_h) / 1.5,
            (log_g - 1) / 1.5,
            (log_g - log_h) / 1.5,
            log_h - 1,
            2 * torch.log1p(height / distance) - 1,
            (log_r - 3.4) / 1.1,
            (log_r - log_h - 2.4) / 1.4,
            3 * torch.log1p(height / reach) - 0.5,
        ]
        layers = [nn.functional.one_hot(i, len(LAYERS)).to(width.dtype) for i in (signal, ground)]
        features = torch.cat([*layers, torch.stack(continuous, 1)], 1)
        static = self.static(features)
        u = width / height
        f_u = 6 + (2 * np.pi - 6) * torch.exp(-((30.666 / u) ** 0.7528))
        z_air = 59.96 * torch.log(f_u / u + torch.sqrt(1 + (2 / u) ** 2))
        inductance = z_air / C0 * 1e9 * torch.exp(static[:, 0])  # nH/m
        capacitance = 3.9 / (C0 * z_air) * 1e9 * torch.exp(static[:, 1])  # nF/m
        surface = torch.sqrt(np.pi * MU0 * 1e9 * self.poles / sigma[:, None])
        r = surface / (2e-6 * (width + thickness))[:, None] * torch.exp(static[:, 5:])
        r0 = 1 / (sigma * width * thickness)
        if self.kind == "even":
            r0 = r0 + 1 / (ground_sigma * ground_thickness * (gap / 2 + width + margin))
        elif self.kind != "odd":
            plane = ground_sigma * ground_thickness * (width + 2 * margin)
            side = 2 * sigma * thickness * reach if self.kind == "side_ground" else 0.0
            r0 = r0 + 1 / (plane + side)
        x = f[:, None] / self.poles
        damping = 1 / (1 + x * x)
        omega = 2 * np.pi * f
        real = r0 * 1e12 + (r * x * x * damping).sum(1)
        imag = omega * inductance + (r * x * damping).sum(1)
        return self._disperse(real, imag, omega * capacitance, self.wave(features)[:, 6:], f)

    @staticmethod
    def _disperse(
        real: torch.Tensor,
        imag: torch.Tensor,
        y: torch.Tensor,
        terms: torch.Tensor,
        f: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply the dispersion factors p on the phase constant and a on the attenuation.

        With sqrt(z j y) = alpha + j beta the new impedance is (a alpha + j p beta)² / (j p y),
        multiplied out here so that a small loss does not cancel.
        """
        q = f / 500
        softplus = nn.functional.softplus
        p = 1 + (0.003 * terms[:, 0] * q + 0.01 * terms[:, 1] * q * q) / (
            1 + softplus(terms[:, 2]) * q
        )
        a = 1 + (0.01 * terms[:, 3] * q + 0.03 * terms[:, 4] * q * q) / (
            1 + softplus(terms[:, 5]) * q
        )
        beta2 = (torch.sqrt(real * real + imag * imag) + imag) / 2 * y
        alpha = real * y / (2 * torch.sqrt(torch.clamp(beta2, min=1e-30)))
        new_imag = (p * p * beta2 - a * a * alpha * alpha) / (p * torch.clamp(y, min=1e-9))
        return (
            torch.where(f > 0, a * real, real),
            torch.where(f > 0, new_imag, imag),
            y * p,
        )


class SParameterModule(nn.Module):
    """Networks and line equations of one ONNX file."""

    def __init__(self, kinds: Sequence[Kind]):
        super().__init__()
        self.lines = nn.ModuleList(LineModule(kind) for kind in kinds)
        self.has_gap = tuple(kinds) != ("microstrip",)

    @staticmethod
    def two_port(
        real: torch.Tensor, imag: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """S11 and S21 (real, imaginary) at 50 Ohm of the impedance and susceptance of a line."""
        a, b = -imag * y, real * y  # squared propagation constant times length
        size = torch.sqrt(a * a + b * b)
        ti = torch.sqrt((size - a) / 2)
        tr = b / (2 * torch.clamp(ti, min=1e-9))
        cosh, sinh, cos, sin = torch.cosh(tr), torch.sinh(tr), torch.cos(ti), torch.sin(ti)
        sinh_r, sinh_i = sinh * cos, cosh * sin
        divisor, short = torch.clamp(size, min=1e-12), size < 1e-5
        ratio_r = torch.where(short, 1 + a / 6, (sinh_r * tr + sinh_i * ti) / divisor)
        ratio_i = torch.where(short, b / 6, (sinh_i * tr - sinh_r * ti) / divisor)
        series_r = (real * ratio_r - imag * ratio_i) / 50
        series_i = (real * ratio_i + imag * ratio_r) / 50
        shunt_r, shunt_i = -y * ratio_i * 50, y * ratio_r * 50
        total_r = 2 * cosh * cos + series_r + shunt_r
        total_i = 2 * sinh * sin + series_i + shunt_i
        square = total_r * total_r + total_i * total_i
        diff_r, diff_i = series_r - shunt_r, series_i - shunt_i
        return (
            (diff_r * total_r + diff_i * total_i) / square,
            (diff_i * total_r - diff_r * total_i) / square,
            2 * total_r / square,
            -2 * total_i / square,
        )

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        columns = [x[:, 0] for x in inputs]
        width = columns.pop(0)
        gap = columns.pop(0) if self.has_gap else torch.ones_like(width)
        margin, length, signal, ground, f = columns
        margin = torch.clamp(margin, max=MARGIN[1])
        signal, ground = (torch.round(x).to(torch.int64) for x in (signal, ground))
        modes = []
        for line in self.lines:
            immittance = line(signal, ground, width, gap, margin, f * 1e-9)
            modes.append(self.two_port(*(x * length * 1e-6 for x in immittance)))
        if len(modes) == 1:
            return modes[0]
        even, odd = modes
        same = [(p + q) / 2 for p, q in zip(even, odd, strict=True)]
        other = [(p - q) / 2 for p, q in zip(even, odd, strict=True)]
        return (*same, *other)


def _name_outputs(model: onnx.ModelProto, ports: int) -> None:
    """
    Give every S-parameter its own output.

    The graph computes each distinct value once: reflection and transmission of the own line,
    for a pair followed by those into the other line.
    """
    graph = model.graph
    computed, template = [output.name for output in graph.output], graph.output[0]
    outputs = []
    for i in range(ports):
        for j in range(ports):
            same_line = ports == 2 or i % 2 == j % 2
            same_end = i == j if ports == 2 else i // 2 == j // 2
            first = (0 if same_line else 4) + (0 if same_end else 2)
            for k, part in enumerate(("real", "imag")):
                output = onnx.ValueInfoProto()
                output.CopyFrom(template)
                output.name = f"S{i + 1}{j + 1}_{part}"
                outputs.append(output)
                node = onnx.helper.make_node("Identity", [computed[first + k]], [output.name])
                graph.node.append(node)
    del graph.output[:]
    graph.output.extend(outputs)


def input_ranges(names: Sequence[str]) -> dict[str, dict[str, float]]:
    """Trained range of the inputs over all layers; layers have a step of 1."""
    limits = {
        "width": (min(w[0] for w in WIDTH.values()), max(w[1] for w in WIDTH.values())),
        "gap": (min(g[0] for g in GAP.values()), max(g[1] for g in GAP.values())),
        "margin": MARGIN,
        "length": (1.0, 5000.0),
        "signal_layer": (1.0, float(len(LAYERS) - 1)),
        "ground_layer": (0.0, float(len(LAYERS) - 2)),
        "frequency": (0.0, 500e9),
    }
    ranges = {name: {"min": limits[name][0], "max": limits[name][1]} for name in names}
    for name in ("signal_layer", "ground_layer"):
        ranges[name]["step"] = 1.0
    return ranges


def input_constraints(names: Sequence[str], *, side_ground: bool) -> list[str]:
    """What the ranges cannot say: the order of the layers and the limits per signal layer."""

    def limit(table: dict[str, tuple[float, float]], k: int) -> str:
        top2, top1 = table["TopMetal2"][k], table["TopMetal1"][k]
        inner = f"({top1:g} if signal_layer == 5 else {table['Metal5'][k]:g})"
        return f"({top2:g} if signal_layer == 6 else {inner})"

    rules = ["ground_layer < signal_layer"]
    for name, table in (("width", WIDTH), ("gap", GAP)):
        if name in names:
            rules += [f"{name} >= {limit(table, 0)}", f"{name} <= {limit(table, 1)}"]
    if side_ground:
        rules.append(f"margin >= gap + {MARGIN[0]:g}")
    return rules


def export_onnx(directory: str, models: Sequence[str] = tuple(MODELS)) -> list[str]:
    """
    Write the line model as ONNX files.

    Args:
        directory: Folder for the files; it is created if needed.
        models: Which of :data:`MODELS` to write.

    Returns:
        Paths of the files.
    """
    os.makedirs(directory, exist_ok=True)
    example = {
        "width": 8.0,
        "gap": 4.0,
        "margin": 100.0,
        "length": 100.0,
        "signal_layer": 6.0,
        "ground_layer": 4.0,
        "frequency": 1.3e11,
    }
    paths = []
    for name in models:
        kinds = MODELS[name]
        module = SParameterModule(kinds).eval()
        inputs = [key for key in example if key != "gap" or module.has_gap]
        rows = [[1.0, 1.0 if "layer" in key else 1.1] for key in inputs]
        columns = [
            torch.tensor([[example[key] * x] for x in row])
            for key, row in zip(inputs, rows, strict=True)
        ]
        batch = torch.export.Dim("batch_size")
        path = os.path.join(directory, f"{name}.onnx")
        torch.onnx.export(
            module,
            args=tuple(columns),
            f=path,
            input_names=inputs,
            output_names=[f"value_{k}" for k in range(4 * len(kinds))],
            dynamic_shapes=(tuple({0: batch} for _ in inputs),),
            external_data=False,
            dynamo=True,
            verbose=False,
        )
        model = onnx.load(path)
        for node in model.graph.node:
            del node.metadata_props[:]  # contains paths of this computer
        _name_outputs(model, 2 * len(kinds))
        metadata = {
            "input_parameter_ranges": input_ranges(inputs),
            "input_constraints": input_constraints(inputs, side_ground=kinds == ("side_ground",)),
            "physics_guarantees": {"passive": True, "reciprocal": True},
        }
        for key, value in metadata.items():
            entry = model.metadata_props.add()
            entry.key, entry.value = key, json.dumps(value)
        onnx.checker.check_model(model)
        onnx.save(model, path)
        paths.append(path)
    return paths
