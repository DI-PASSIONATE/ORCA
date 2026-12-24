---
title: Transmission Lines
description: >-
  A trained model of transmission lines in IHP SG13G2 with selectable signal and
  ground layer: impedance, loss and S-parameters from 0 Hz to 500 GHz, a SPICE
  subcircuit and an ONNX export for COBRA, without any EM simulation.
---

# Transmission Lines

`orca.lines` is a ready-made model of transmission lines in IHP SG13G2. You choose the signal layer, the ground layer and the dimensions and get the line in milliseconds. It comes trained, so it needs no EM simulation, and only the ONNX export needs PyTorch.

```python
import numpy as np
from orca.lines import TransmissionLine, width_for

line = TransmissionLine("TopMetal2", "Metal5", width=8.4)
line.z0(130e9)      # 50.0 - 1.1j Ohm
line.n_eff(130e9)   # 1.866
line.loss(130e9)    # 0.935 dB/mm

f = np.linspace(0, 300e9, 301)
line.network(f, length=200.0).write_touchstone("line.s2p")

width_for(50, "TopMetal1", "Metal3", f=100e9)  # width in µm for 50 Ohm
```

Lengths are in µm and frequencies in Hz.

## Kinds of lines

| Kind | Arguments | Ports |
|---|---|---|
| Microstrip | `width` | 2 |
| Ground on both sides in the signal layer | `width`, `side_gap` | 2 |
| Coupled pair | `width`, `pair_gap` | 4: 1 and 2 at the near end of line A and B, 3 and 4 at the far end |

```python
TransmissionLine("TopMetal1", "Metal3", width=4.0, side_gap=5.0)
TransmissionLine("TopMetal2", "Metal5", width=5.0, pair_gap=4.0)
TransmissionLine("TopMetal2", "Metal5", width=8.0, margin=20.0)  # narrow ground plane
```

`margin` is the width of the ground plane beside the line. Without it the plane is wide. At 130 GHz a plane that ends 10 µm beside a line in TopMetal2 raises its loss by 13 % over Metal5 and by 26 % over Metal1, so give the margin when space is limited. A side ground reaches from its gap to the edge of the ground plane and is tied to it with vias.

A pair has two modes with values per line: `line.z0(f, 0)` is the even and `line.z0(f, 1)` the odd mode. The differential impedance is twice the odd one.

## Range

| Signal layer | Width | Gaps | Ground layer |
|---|---|---|---|
| `Metal2` to `Metal5` | 0.2 to 20 µm | 0.21 to 20 µm | any metal below |
| `TopMetal1` | 1.64 to 30 µm | 1.64 to 30 µm | any metal below |
| `TopMetal2` | 2 to 30 µm | 2 to 30 µm | any metal below |

The `margin` starts at 5 µm. Dimensions outside of these ranges raise a `ValueError`. The model covers 0 Hz to 500 GHz and any length.

`stackup` selects the layer stack: `"IHP"` (default, the passivation follows the shape of TopMetal2), `"passi3D"` (the conformal stack of gds2palace), `"planar"` (`SG13G2_200um.xml`) and `"nosub"` (planar without silicon, `SG13G2_nosub.xml`). Compare with an EM simulation in the stack that simulation used: the line above has an effective index of 1.87 with the conformal and of 1.94 with the planar passivation.

## Circuit simulation

`line.spice(length)` returns a subcircuit `tline a b ref` of resistors, inductors, capacitors and coupled inductors, which ngspice and Xyce read. All elements are positive and constant, so it works in DC, AC, transient and harmonic balance simulations.

```python
with open("line.lib", "w") as file:
    file.write(line.spice(200.0, name="line200", fmax=300e9))
```

For 42 random lines of 50 µm to 1 mm its S-parameters differ from those of the model by at most 0.0015 up to 130 GHz and 0.005 up to 300 GHz.

## COBRA

```python
from orca.lines.onnx_export import export_onnx

export_onnx("onnx")  # sg13g2_microstrip.onnx, sg13g2_side_ground.onnx, sg13g2_coupled_pair.onnx
```

The files have the same interface as the surrogates of the pipeline, including the trained ranges and constraints. Their inputs are `width`, `gap`, `margin` and `length` in µm, `signal_layer` and `ground_layer` as numbers from 0 (Metal1) to 6 (TopMetal2), and `frequency` in Hz. An optimizer can therefore change the layers as well as the dimensions.

## Field solver

With `source="solver"` the field solvers behind the training data compute the line instead of the networks, which takes about 20 seconds per line. That is the way to check a single line, and with your own `LayerStack` it also works for another chip process.

## How it works

A line of constant cross-section is fully described by its series impedance and capacitance per metre. Two small networks per kind of line predict them:

1. The first network gives R', L' and C' of the quasi-static field. R' and L' are sums of positive R-L branches, which describe the skin effect from 0 Hz on.
2. The second network gives how much the full-wave field changes the phase constant and the attenuation at high frequency (dispersion).

The S-parameters follow from the line equations. The length therefore enters exactly, 0 Hz is the ohmic resistance, and every line is passive and reciprocal.

The training data come from two-dimensional field solvers of the cross-section, not from 3-D simulations. The 19824 cross-sections, 3024 of them kept for the test below, took about 100 core hours.

## Accuracy

On 3024 random cross-sections the networks have not seen, 50 µm to 1 mm long. The errors of phase constant, loss and impedance are those at the worst frequency of each line between 60 and 500 GHz.

| Difference to the field solvers | Median | 95 % of the lines | 99 % of the lines |
|---|---|---|---|
| Mean \|ΔS\| | 0.00006 | 0.0002 | 0.0003 |
| Largest \|ΔS\| | 0.0002 | 0.0009 | 0.0014 |
| Phase constant | 0.009 % | 0.027 % | 0.043 % |
| Loss | 0.14 % | 0.31 % | 0.45 % |
| Characteristic impedance | 0.009 % | 0.027 % | 0.042 % |

From 1 GHz on, where the resistance is as large as the reactance, 99 % of the lines are within 0.25 % in the phase constant and 0.7 % in the loss. The largest errors from 60 GHz on, 0.27 % in the phase constant and 2.2 % in the loss, belong to an 11 µm wide line in Metal2 over Metal1 with the smallest gap and little side ground.

[Palace](https://awslabs.github.io/palace/) can compute the wave modes of a cross-section as well. In 300 such runs on 60 random microstrips and coupled pairs at 10 to 500 GHz, the model differs from it by 0.010 % in the phase constant and 0.05 % in the loss in the median, 95 % of the runs are within 0.03 % and 0.2 %, all within 0.08 % and 0.5 %. The figure shows four more lines.

In 97 runs on 20 random lines with a side ground of 5 to 48 µm width, the model is within 0.12 % in the phase constant and 1.2 % in the loss from 60 GHz on, and within 1 % and 4.3 % at 10 GHz. The difference comes from the vias: Palace needs a solid via wall between side ground and ground plane, and this wall also conducts along the line, which the model leaves out. With the same wall, the field solvers agree with Palace within 0.04 % at all frequencies.

Below 10 GHz there is a comparison with a second Palace setup that uses a mesh of its own: for five TopMetal2 lines over Metal1, 3 to 25 µm wide, R' and L' of the field solver agree with it within 0.04 % from 0.1 to 20 GHz when both use the same outer boundary.

In full 3-D simulations of three lines at 100 to 500 GHz, the phase constant is 0.06 to 0.16 % above that of the field solvers on the finest mesh and the loss differs by up to 2.5 %. The offset in the phase shrinks when the mesh is refined.

![Effective index and loss of four lines from the model and from Palace](transmission_lines.png)

## Limits

- Straight, uniform lines. Bends, tees and open ends are not included.
- Smooth metal of nominal thickness at room temperature, no metal fill.
- The vias of a side ground tie it to the ground plane, but their own current along the line is not counted. A solid via wall lowers the loss by up to 1 % from 60 GHz on and by a few percent at 10 GHz.
- The silicon enters through its permittivity only. Beside a narrow ground plane a real line also radiates into the silicon, which adds loss the model does not show.
- At several hundred GHz the characteristic impedance of a line depends on its definition. The model uses the quasi-static one.
- The model has not been compared with measured lines yet.
