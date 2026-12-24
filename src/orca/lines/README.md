## Transmission lines
This folder contains a ready-made model of transmission lines in IHP SG13G2, independent of the pipeline stages. How to use it, its range and its accuracy: [docs/transmission_lines.md](../../../docs/transmission_lines.md).

- [`model.py`](model.py) — `TransmissionLine` and `width_for`: the networks, the line equations and the S-parameters.
- [`weights.npz`](weights.npz) — the trained networks.
- [`cross_section.py`](cross_section.py) — layer stacks (`LayerStack`, `sg13g2`) and the quasi-static field solver of the cross-section: R', L' and C' from 0 Hz on.
- [`full_wave.py`](full_wave.py) — the full-wave solver of the cross-section, which gives the dispersion.
- [`netlist.py`](netlist.py) — the SPICE subcircuit of positive R, L, C and coupled inductors.
- [`onnx_export.py`](onnx_export.py) — the ONNX files for COBRA; the only file that needs PyTorch.
- [`training.py`](training.py) — chooses the cross-sections, solves them and trains the networks.

To train the networks again, for example with a wider range of dimensions or another process:

```python
from orca.lines.training import KINDS, generate_data, pack, train

if __name__ == "__main__":
    generate_data("data.npz")  # about 100 core hours
    for kind in KINDS:
        for part in ("static", "dispersion"):
            train(["data.npz"], kind, part, "networks")
    pack("networks", "src/orca/lines/weights.npz")
```

The ranges are `WIDTH`, `GAP` and `MARGIN` in `model.py`, the layers and dielectrics are in `sg13g2` in `cross_section.py`.
