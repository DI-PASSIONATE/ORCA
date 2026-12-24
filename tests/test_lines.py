"""Tests of the transmission-line model: physics, field solvers, netlist, ONNX and training."""

from __future__ import annotations

import json

import numpy as np
import pytest

from orca.geometry.constraints import is_feasible_by, validate_constraint
from orca.lines import (
    GAP,
    LAYERS,
    MARGIN,
    STACKUPS,
    WIDTH,
    LayerStack,
    TransmissionLine,
    model,
    training,
    width_for,
)
from orca.lines.cross_section import (
    EPS0,
    MU0,
    SeriesImpedance,
    capacitance,
    cross_section,
    dc_resistance,
)
from orca.lines.full_wave import dispersion
from orca.lines.model import approximation, weights
from orca.lines.netlist import chain, ladder

F = np.array([0, 1e6, 1e9, 30e9, 130e9, 300e9, 500e9])


def random_line(rng, kind=None):
    """Arguments of a TransmissionLine anywhere in the trained range."""
    signal = LAYERS[rng.integers(1, len(LAYERS))]
    kind = kind or rng.choice(["microstrip", "side_gap", "pair_gap"])
    low, high = np.log(GAP[signal])
    gap = float(np.exp(rng.uniform(low, high)))
    options = {} if kind == "microstrip" else {str(kind): gap}
    margin = float(np.exp(rng.uniform(*np.log(MARGIN))))
    return {
        "signal": signal,
        "ground": LAYERS[rng.integers(LAYERS.index(signal))],
        "width": float(np.exp(rng.uniform(*np.log(WIDTH[signal])))),
        "margin": margin + (gap if kind == "side_gap" else 0),
        "stackup": STACKUPS[rng.integers(len(STACKUPS))],
        **options,
    }


@pytest.fixture(params=range(12))
def line(request):
    return TransmissionLine(**random_line(np.random.default_rng(request.param)))


class TestTransmissionLine:
    def test_is_passive_and_reciprocal(self, line):
        for length in (1, 300, 20000):
            s = line.s(F, length)
            assert np.linalg.svd(s, compute_uv=False).max() <= 1 + 1e-12
            np.testing.assert_allclose(s, s.transpose(0, 2, 1), atol=1e-14)

    def test_pieces_in_a_row_make_the_whole_line(self, line):
        f = F[1:]
        short, rest, whole = (line.network(f, length) for length in (70, 130, 200))
        np.testing.assert_allclose((short**rest).s, whole.s, atol=1e-9)

    def test_is_a_resistor_at_0_hz(self):
        line = TransmissionLine("TopMetal1", "Metal3", 4.0)
        s = line.s(0, 500)[0]
        total = line.modes[0].r0 * 500e-6
        assert s[0, 0] == pytest.approx(total / (total + 100))
        assert s[1, 0] == pytest.approx(100 / (total + 100))

    def test_known_line(self):
        """50 Ohm over Metal5: the values every design in this process starts from."""
        line = TransmissionLine("TopMetal2", "Metal5", 8.4)
        assert line.z0(130e9).real == pytest.approx(50, abs=0.5)
        assert line.n_eff(130e9) == pytest.approx(1.866, abs=0.01)
        assert line.loss(130e9) == pytest.approx(0.93, abs=0.02)

    def test_a_wide_ground_plane_is_the_default(self):
        reference = TransmissionLine("TopMetal2", "Metal1", 12.0).gamma(F[1:])
        for margin in (200, 5000):
            line = TransmissionLine("TopMetal2", "Metal1", 12.0, margin=margin)
            np.testing.assert_array_equal(line.gamma(F[1:]), reference)
        narrow = TransmissionLine("TopMetal2", "Metal1", 12.0, margin=10)
        assert narrow.loss(130e9) > 1.1 * TransmissionLine("TopMetal2", "Metal1", 12.0).loss(130e9)

    def test_ports_of_a_pair(self):
        s = TransmissionLine("TopMetal2", "Metal3", 6.0, pair_gap=20.0).s(100e9, 100)[0]
        assert abs(s[2, 0]) > 0.9  # along line A
        assert abs(s[1, 0]) < 0.1  # near end of line B
        assert abs(s[3, 0]) < 0.1  # far end of line B
        np.testing.assert_allclose(s[1::2, 1::2], s[0::2, 0::2])

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            (("TopMetal2", "Metal9", 8), "Unknown layer"),
            (("Metal3", "Metal3", 1), "not below"),
            (("Metal1", "Metal2", 1), "not below"),
            (("TopMetal2", "Metal5", 1.9), "width of 1.9"),
            (("Metal2", "Metal1", 21), "width of 21"),
        ],
    )
    def test_rejects_lines_it_does_not_know(self, arguments, message):
        with pytest.raises(ValueError, match=message):
            TransmissionLine(*arguments)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"side_gap": 1.0}, "gap of 1"),
            ({"pair_gap": 31.0}, "gap of 31"),
            ({"side_gap": 5.0, "pair_gap": 5.0}, "cannot be combined"),
            ({"margin": 4.0}, "margin of 4"),
            ({"side_gap": 10.0, "margin": 14.0}, "side ground"),
            ({"stackup": "SG25"}, "Unknown stackup"),
        ],
    )
    def test_rejects_dimensions_it_does_not_know(self, options, message):
        with pytest.raises(ValueError, match=message):
            TransmissionLine("TopMetal2", "Metal5", 8.0, **options)

    @pytest.mark.parametrize("options", [{}, {"side_gap": 6.0}, {"pair_gap": 6.0}])
    def test_width_for_an_impedance(self, options):
        width = width_for(50, "TopMetal2", "Metal5", 130e9, **options)
        line = TransmissionLine("TopMetal2", "Metal5", width, **options)
        assert line.z0(130e9, len(line.modes) - 1).real == pytest.approx(50, abs=1e-6)
        with pytest.raises(ValueError, match="out of reach"):
            width_for(200, "TopMetal2", "Metal5", **options)


class TestFieldSolvers:
    @pytest.mark.parametrize(
        "options", [{}, {"side_gap": 1.0, "margin": 21.0}, {"pair_gap": 1.0, "margin": 20.0}]
    )
    def test_the_networks_reproduce_the_solver(self, options):
        net, solver = (
            TransmissionLine("Metal3", "Metal2", 1.0, **options, source=s, dispersion=False)
            for s in ("net", "solver")
        )
        for mode in range(len(net.modes)):
            ratio = net.gamma(F[2:], mode) / solver.gamma(F[2:], mode)
            np.testing.assert_allclose(ratio.real, 1, atol=2e-3)
            np.testing.assert_allclose(ratio.imag, 0, atol=2e-3)
            assert net.modes[mode].r0 == pytest.approx(solver.modes[mode].r0)

    def test_a_uniform_dielectric_guides_a_plane_wave(self):
        """Then L' C' = µ0 eps outside of the metal, and a full-wave solution changes nothing."""
        metals = {"ground": (0.0, 1.0, 5.8e7), "line": (5.0, 1.0, 5.8e7)}
        stack = LayerStack("uniform", metals, ((-np.inf, np.inf, 4.0, 0.0),))
        section, f = cross_section(stack, "line", "ground", 10.0), np.array([300e9])
        z = SeriesImpedance(section)(f)
        external = (z.imag - z.real) / (2 * np.pi * f)  # inside: as much reactance as resistance
        product = external * capacitance(section) / (4 * MU0 * EPS0)
        np.testing.assert_allclose(product, 1, atol=3e-3)
        ratios, residual = dispersion(section, f)
        np.testing.assert_allclose(ratios, 1, atol=1e-3)
        assert residual < 1e-6

    @pytest.mark.parametrize("kind", training.KINDS)
    def test_resistance_at_0_hz(self, kind):
        sample = training.Sample(kind, 6, 2, 7.0, 0.0 if kind == "microstrip" else 4.0, 30.0, False)
        section = sample.section(training.sg13g2())
        columns = (np.array([value]) for value in sample[1:6])
        assert approximation(kind, *columns).dc[0] == pytest.approx(
            dc_resistance(section, training.MODES[kind]), rel=1e-6
        )


def solve_netlist(text, f):
    """S-parameters of a subcircuit of R, L, C and K between its first two nodes and ref."""
    parts = [row.split() for row in text.splitlines() if row[0] in "RLC"]
    couplings = [row.split() for row in text.splitlines() if row[0] == "K"]
    names = dict.fromkeys(["a", "b", *(n for part in parts for n in part[1:3] if n != "ref")])
    node = {name: i for i, name in enumerate(names)}
    coils = [part for part in parts if part[0][0] == "L"]
    index = {part[0]: i for i, part in enumerate(coils)}
    inductance = np.diag([float(part[3]) for part in coils])
    for _, a, b, k in couplings:
        i, j = index[a], index[b]
        mutual = float(k) * np.sqrt(inductance[i, i] * inductance[j, j])
        inductance[i, j] = inductance[j, i] = mutual

    def incidence(chosen):
        matrix = np.zeros((len(chosen), len(node)))
        for row, part in zip(matrix, chosen, strict=True):
            for name, sign in ((part[1], 1), (part[2], -1)):
                if name != "ref":
                    row[node[name]] += sign
        return matrix

    def stamp(letter, power):
        chosen = [part for part in parts if part[0][0] == letter]
        values = np.array([float(part[3]) for part in chosen]) ** power
        return incidence(chosen).T @ (values[:, None] * incidence(chosen))

    conductance, susceptance = stamp("R", -1), stamp("C", 1)
    reluctance = incidence(coils).T @ np.linalg.solve(inductance, incidence(coils))
    result = []
    for omega in 2 * np.pi * f:
        y = conductance + 1j * omega * susceptance + reluctance / (1j * omega)
        z = np.linalg.inv(y)[:2, :2] / 50
        result.append((z - np.eye(2)) @ np.linalg.inv(z + np.eye(2)))
    return np.array(result)


class TestNetlist:
    @pytest.mark.parametrize("length", [50, 400])
    def test_subcircuit_has_the_s_parameters_of_the_line(self, length):
        line = TransmissionLine("TopMetal2", "Metal5", 8.0, side_gap=6.0)
        f = np.array([0.1, 1, 30, 130, 300]) * 1e9
        difference = abs(solve_netlist(line.spice(length), f) - line.s(f, length)).max((1, 2))
        assert difference[:-1].max() < 1e-3
        assert difference[-1] < 5e-3

    def test_all_elements_are_positive(self, line):
        element = ladder(line) if line.pair_gap is None else None
        if element is None:
            with pytest.raises(NotImplementedError):
                line.spice(100)
            return
        assert min(*element[:3], *element.section_r, *element.section_l) > 0
        assert element.dispersion >= 0
        assert element.error_r < 0.02
        assert element.error_x < 0.002

    @pytest.mark.parametrize("cells", [4, 5, 30])
    def test_inductors_of_the_chain_are_passive(self, cells):
        _, series, own, coupling = chain(cells)
        assert own.min() > 0
        mutual = coupling * np.sqrt(own[:-1] * own[1:])
        matrix = np.diag(own) + np.diag(mutual, 1) + np.diag(mutual, -1)
        assert np.linalg.eigvalsh(matrix).min() > 0
        np.testing.assert_allclose(matrix.sum(0), series)


class TestOnnxExport:
    @pytest.fixture(scope="class")
    def pair(self, tmp_path_factory):
        from orca.lines.onnx_export import export_onnx

        return export_onnx(str(tmp_path_factory.mktemp("onnx")), ["sg13g2_coupled_pair"])[0]

    def test_reproduces_the_model(self, pair):
        import onnxruntime as ort

        session, rng = ort.InferenceSession(pair), np.random.default_rng(0)
        names = [output.name for output in session.get_outputs()]
        for _ in range(10):
            options = random_line(rng, "pair_gap") | {"stackup": "IHP"}
            values = {
                "width": options["width"],
                "gap": options["pair_gap"],
                "margin": options["margin"],
                "length": 200,
                "signal_layer": LAYERS.index(options["signal"]),
                "ground_layer": LAYERS.index(options["ground"]),
                "frequency": F,
            }
            inputs = {
                name: np.broadcast_to(value, len(F)).astype(np.float32)[:, None]
                for name, value in values.items()
            }
            results = map(np.asarray, session.run(names, inputs))
            outputs = dict(zip(names, results, strict=True))
            s = TransmissionLine(**options).s(F, 200)
            for i in range(4):
                for j in range(4):
                    entry = f"S{i + 1}{j + 1}"
                    predicted = outputs[f"{entry}_real"] + 1j * outputs[f"{entry}_imag"]
                    np.testing.assert_allclose(predicted, s[:, i, j], atol=2e-5)

    def test_metadata_describe_the_trained_range(self, pair):
        import onnx

        entries = {entry.key: entry.value for entry in onnx.load(pair).metadata_props}
        ranges = json.loads(entries["input_parameter_ranges"])
        rules = json.loads(entries["input_constraints"])
        assert ranges["frequency"] == {"min": 0, "max": 500e9}
        assert json.loads(entries["physics_guarantees"]) == {"passive": True, "reciprocal": True}
        for rule in rules:
            validate_constraint(rule, list(ranges))
        rng, seen = np.random.default_rng(0), set()
        for _ in range(300):
            values = {name: rng.uniform(r["min"], r["max"]) for name, r in ranges.items()}
            for name in ("signal_layer", "ground_layer"):
                values[name] = round(values[name])
            layers = [LAYERS[values[name]] for name in ("signal_layer", "ground_layer")]
            size = {"pair_gap": values["gap"], "margin": values["margin"]}
            try:
                TransmissionLine(*layers, values["width"], **size)
                known = True
            except ValueError:
                known = False
            assert is_feasible_by(rules, values) == known
            seen.add(known)
        assert seen == {True, False}


class TestTraining:
    def data(self, kind, cases, seed=0):
        """Made-up solutions close to the approximation, enough for the mathematics."""
        rng = np.random.default_rng(seed)
        every = [sample for sample in training.sample_plan() if sample.kind == kind]
        chosen = [every[i] for i in rng.choice(len(every), cases, replace=False)]
        names = training.Sample._fields
        data = {name: np.array([s[k] for s in chosen]) for k, name in enumerate(names)}
        data["kind"] = np.full(cases, training.KINDS.index(kind))
        base = approximation(kind, *(data[name] for name in names[1:6]))
        x = training.FREQUENCIES[:, None] / training.POLES
        skin_r, skin_l = x * x / (1 + x * x), 1 / (1 + x * x) / (2 * np.pi * training.POLES)
        factor = 1 + 0.1 * np.sin(base.features[:, 14:15])
        data["r"] = base.dc[:, None] + factor * (base.resistances @ skin_r.T)
        data["l"] = factor * (base.inductance[:, None] + base.resistances @ skin_l.T)
        data["c"] = factor * np.outer(base.capacitance, np.ones(len(STACKUPS)))
        data["wave"] = 1 + 0.01 * rng.uniform(size=(cases, 2, 2, len(training.WAVE_FREQUENCIES)))
        return data

    def test_plan_stays_in_the_trained_range(self):
        samples = training.sample_plan()
        assert len(samples) == 21 * 4 * sum(training.POINTS)
        for sample in samples[::37]:
            TransmissionLine(
                LAYERS[sample.signal],
                LAYERS[sample.ground],
                sample.width,
                side_gap=sample.gap if sample.kind == "side_ground" else None,
                pair_gap=sample.gap if sample.kind in {"even", "odd"} else None,
                margin=sample.margin,
            )

    def test_data_and_solver_describe_the_same_line(self, monkeypatch):
        """In both layer stacks, whose passivation differs above every signal layer."""
        f = np.array([400e9, 500e9])
        monkeypatch.setattr(training, "FREQUENCIES", f)
        for module in (model, training):
            monkeypatch.setattr(module, "WAVE_FREQUENCIES", f)
        data = training.solve(training.Sample("microstrip", 5, 3, 4.0, 0.0, 10.0, False))
        z = data["r"] + 2j * np.pi * f * data["l"]
        stacks = STACKUPS.index("nosub"), STACKUPS.index("IHP")
        for i, (phase, loss) in zip(stacks, data["wave"], strict=True):
            line = TransmissionLine(
                "TopMetal1", "Metal4", 4.0, margin=10.0, stackup=STACKUPS[i], source="solver"
            )
            static = np.sqrt(z * 2j * np.pi * f * data["c"][i])
            expected = loss * static.real + 1j * phase * static.imag
            np.testing.assert_allclose(line.gamma(f), expected, rtol=1e-6)

    @pytest.mark.parametrize("target", [training.StaticTarget, training.DispersionTarget])
    def test_derivatives(self, target):
        target, rng = target(self.data("side_ground", 6), "side_ground"), np.random.default_rng(1)
        network = training.Network((target.features.shape[1], 7, 5, target.outputs))
        network.parameters += 0.1 * rng.standard_normal(len(network.parameters))
        start, direction = network.parameters.copy(), rng.standard_normal(len(network.parameters))
        _, gradient, matrix = training.normal_equations(network, target)
        errors = []
        for step in (1e-6, -1e-6):
            network.parameters[:] = start + step * direction
            y = network.forward(target.features)[0]
            errors.append(target.errors(y)[0].ravel())
        slope, middle = (errors[0] - errors[1]) / 2e-6, (errors[0] + errors[1]) / 2
        full = np.tril(matrix) + np.tril(matrix, -1).T
        assert direction @ full @ direction == pytest.approx(slope @ slope, rel=1e-5)
        assert gradient @ direction == pytest.approx(middle @ slope, rel=1e-5)

    def test_fit_reproduces_the_data(self, tmp_path, monkeypatch):
        monkeypatch.setitem(training.HIDDEN, "static", (6, 6))
        path = str(tmp_path / "data.npz")
        np.savez(path, **self.data("even", 60))
        errors = training.train([path], "even", "static", str(tmp_path), steps=25)
        assert set(errors) == {"r", "l", "c"}
        assert max(errors.values()) < 0.03
        with np.load(tmp_path / "even.npz") as saved:
            assert sorted(saved.files) == sorted(
                f"even.{i}.{name}" for i in range(3) for name in ("weight", "bias")
            )

    def test_shipped_weights_are_complete(self):
        for kind in training.KINDS:
            static, wave = (weights()[f"{kind}{part}.0.weight"] for part in ("", ".dispersion"))
            assert static.shape[1] == wave.shape[1] == 23
            assert np.isfinite(static).all()
