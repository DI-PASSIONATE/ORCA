"""Merging Palace results into Touchstone files: DC extrapolation and port de-embedding."""

import json
import logging
import os

import numpy as np
import pytest

skrf = pytest.importorskip("skrf")

from orca.simulation.combine_snp_results import extrapolate_to_DC

R_SERIES = 2.0
L_SERIES = 1e-9


def _series_rl(frequencies: np.ndarray) -> "skrf.Network":
    """A series R-L between two 50 Ohm ports."""
    z = R_SERIES + 2j * np.pi * frequencies * L_SERIES
    s11 = z / (z + 100)
    s21 = 100 / (z + 100)
    s = np.stack([np.stack([s11, s21], -1), np.stack([s21, s11], -1)], -2)
    return skrf.Network(frequency=skrf.Frequency.from_f(frequencies, unit="hz"), s=s, z0=50)


def test_uneven_sweep_keeps_its_frequencies(tmp_path):
    # Points near DC added to a 1 GHz sweep, as the presets' fpoint does
    frequencies = np.concatenate(([10e6, 20e6, 0.1e9, 0.5e9], np.arange(1, 31) * 1e9))
    path = os.path.join(tmp_path, "rl.s2p")
    _series_rl(frequencies).write_touchstone(path)

    result = skrf.Network(extrapolate_to_DC(path) + ".s2p")

    np.testing.assert_allclose(result.f, np.concatenate(([0.0], frequencies)))
    np.testing.assert_allclose(result.s[1:], _series_rl(frequencies).s, atol=1e-9)
    # From 10 and 20 MHz, the DC point is the series resistance
    np.testing.assert_allclose(result.s[0], _series_rl(np.array([0.0])).s[0].real, atol=1e-4)


@pytest.mark.parametrize("z0", [50.0, 75.0])
@pytest.mark.parametrize("n_ports", [2, 3])
def test_port_deembedding_removes_each_ports_own_inductance(tmp_path, n_ports, z0):
    """A series L at port k only adds jwL to Z_kk, so de-embedding must take exactly that off."""
    from orca.simulation.combine_snp_results import flat_strip_inductance, port_deembedding

    rng = np.random.default_rng(0)
    frequencies = np.linspace(1e9, 30e9, 30)
    s = 0.4 * (rng.standard_normal((30, n_ports, n_ports)) + 1j * rng.standard_normal((30, n_ports, n_ports)))
    s = (s + s.transpose(0, 2, 1)) / 2  # reciprocal, like a passive layout
    raw = skrf.Network(frequency=skrf.Frequency.from_f(frequencies, unit="hz"), s=s, z0=z0)
    path = os.path.join(tmp_path, f"dut.s{n_ports}p")
    raw.write_touchstone(path)

    # Listed out of port order, with different sizes, as port_information.json may hold them
    sizes = {1: (5.0, 2.0), 2: (8.0, 3.0), 3: (6.0, 1.5)}
    ports = [
        {"portnumber": number, "length": length, "width": width}
        for number, (length, width) in reversed(list(sizes.items())[:n_ports])
    ]
    port_deembedding(path, True, {"ports": ports})

    result = skrf.Network(os.path.join(tmp_path, f"dut_deembedded.s{n_ports}p"))
    inductances = [flat_strip_inductance(*sizes[k + 1], 0, 1e-6) for k in range(n_ports)]
    omega = 2 * np.pi * frequencies[:, None, None]
    expected_z = raw.z - 1j * omega * np.diag(inductances)
    np.testing.assert_allclose(result.z, expected_z, rtol=1e-6, atol=1e-6)
    # The de-embedded file keeps the reference impedance of the simulated one
    np.testing.assert_allclose(result.z0, raw.z0)


def _write_palace_csv(path: str, ntwk: "skrf.Network") -> None:
    """Writes *ntwk* as Palace writes port-S.csv: |S| in dB and arg(S) in degrees per entry."""
    entries = [(i, j) for j in range(ntwk.nports) for i in range(ntwk.nports)]
    header = ["        f (GHz)"]
    for i, j in entries:
        header += [f"|S[{i + 1}][{j + 1}]| (dB)", f"arg(S[{i + 1}][{j + 1}]) (deg.)"]
    lines = [", ".join(header)]
    for k, f in enumerate(ntwk.f):
        row = [f"{f / 1e9:+.8e}"]
        for i, j in entries:
            row += [f"{ntwk.s_db[k, i, j]:+.12e}", f"{ntwk.s_deg[k, i, j]:+.12e}"]
        lines.append(", ".join(row))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


def _simulated_model(tmp_path, ports: list[dict] | None, n_ports: int = 3) -> tuple[str, str]:
    """A gds2palace simulation folder with a Palace result; returns (data dir, results dir)."""
    rng = np.random.default_rng(1)
    frequencies = np.concatenate(([0.1e9, 0.5e9], np.arange(1, 31) * 1e9))
    s = 0.3 * (rng.standard_normal((len(frequencies), n_ports, n_ports)) + 0.5j)
    ntwk = skrf.Network(frequency=skrf.Frequency.from_f(frequencies, unit="hz"), s=(s + s.transpose(0, 2, 1)) / 2)
    sim_path = os.path.join(tmp_path, "palace_sims", "model")
    data_dir = os.path.join(sim_path, "output", "model")
    _write_palace_csv(os.path.join(data_dir, "port-S.csv"), ntwk)
    if ports is not None:
        with open(os.path.join(sim_path, "port_information.json"), "w") as file:
            json.dump({"name": "model", "unit": 1e-6, "ports": ports}, file)
    return data_dir, os.path.join(tmp_path, "results")


def _port(number: int, z0: float = 50.0) -> dict:
    return {"portnumber": number, "Z0": z0, "length": 5.0, "width": 2.0}


def test_traverse_directories_collects_results_in_subdirectories(tmp_path):
    from orca.simulation.combine_snp_results import traverse_directories

    for folder in ("", "a", os.path.join("a", "b")):
        os.makedirs(os.path.join(tmp_path, folder), exist_ok=True)
    expected = {
        os.path.join(tmp_path, "port-S.csv"),
        os.path.join(tmp_path, "a", "b", "port-S.csv"),
        os.path.join(tmp_path, "a", "scalar_results.names"),
    }
    for path in [*expected, os.path.join(tmp_path, "a", "other.csv")]:
        open(path, "w").close()

    assert set(traverse_directories(str(tmp_path))) == expected


def test_debug_messages_format(tmp_path, caplog):
    from orca.simulation.combine_snp_results import convert_to_touchstone

    data_dir, results = _simulated_model(tmp_path, [_port(1), _port(2), _port(3)])
    with caplog.at_level(logging.DEBUG, logger="ORCA"):
        convert_to_touchstone(data_dir, results, "normal")

    messages = [record.getMessage() for record in caplog.records]
    assert "Number of ports: 3" in messages
    assert "Port impedance for Touchstone header: 50.0" in messages


@pytest.mark.parametrize(
    ("ports", "expected_z0"),
    [
        ([_port(1, 50.0), _port(2, 75.0), _port(3, 50.0)], [50.0, 75.0, 50.0]),
        # A tube port (gds2palace >= 0.12) has one entry per wall, all with the port's number
        ([_port(2, 75.0), _port(1), _port(1), _port(3), _port(1)], [50.0, 75.0, 50.0]),
        ([_port(1, 75.0), _port(1, 75.0), _port(2, 75.0), _port(3, 75.0)], [75.0] * 3),
        ([], [50.0] * 3),
    ],
)
def test_header_lists_one_impedance_per_port(tmp_path, ports, expected_z0):
    from orca.simulation.combine_snp_results import convert_to_touchstone

    data_dir, results = _simulated_model(tmp_path, ports)
    convert_to_touchstone(data_dir, results, "normal")

    ntwk = skrf.Network(os.path.join(results, "model.s3p"))
    np.testing.assert_allclose(ntwk.z0[0], expected_z0)


@pytest.mark.parametrize(
    ("touchstone_type", "written"),
    [
        ("normal", {"model.s3p"}),
        ("dc", {"model.s3p", "model_dc.s3p"}),
        ("deembedded", {"model.s3p", "model_deembedded.s3p"}),
        ("dc_deembedded", {"model.s3p", "model_dc.s3p", "model_dc_deembedded.s3p"}),
        ("all", {"model.s3p", "model_dc.s3p", "model_deembedded.s3p", "model_dc_deembedded.s3p"}),
    ],
)
def test_writes_the_variants_the_touchstone_type_needs(tmp_path, touchstone_type, written):
    from orca.simulation.combine_snp_results import convert_to_touchstone

    data_dir, results = _simulated_model(tmp_path, [_port(1), _port(2), _port(3)])
    convert_to_touchstone(data_dir, results, touchstone_type)

    assert set(os.listdir(results)) == written


def test_merged_result_matches_the_palace_result(tmp_path):
    from orca.simulation.combine_snp_results import convert_to_touchstone

    data_dir, results = _simulated_model(tmp_path, [_port(1), _port(2), _port(3)])
    convert_to_touchstone(data_dir, results, "all")

    raw = skrf.Network(os.path.join(results, "model.s3p"))
    dc = skrf.Network(os.path.join(results, "model_dc.s3p"))
    deembedded = skrf.Network(os.path.join(results, "model_deembedded.s3p"))
    dc_deembedded = skrf.Network(os.path.join(results, "model_dc_deembedded.s3p"))
    np.testing.assert_allclose(dc.s[1:], raw.s, atol=1e-9)
    np.testing.assert_allclose(dc_deembedded.s[1:], deembedded.s, atol=1e-9)
    np.testing.assert_allclose(dc_deembedded.s[0], dc.s[0], atol=1e-9)


def test_elmer_port_count_mismatch_raises(tmp_path):
    from orca.simulation.combine_snp_results import parse_elmer_results

    names = os.path.join(tmp_path, "scalar_results.names")
    with open(names, "w") as file:
        # One port by the number of cmf columns, but its imaginary part is two columns away
        file.write("1: value: angular frequency\n2: value: cmf 1 1\n3: value: cmf 1 2\n")
        file.write("4: value: cmf im 1 1\n5: value: cmf im 1 2\n")

    with pytest.raises(ValueError, match=r"scalar_results\.names"):
        parse_elmer_results(names, [], [], [])
