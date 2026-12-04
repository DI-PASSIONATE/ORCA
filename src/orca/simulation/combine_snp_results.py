### SOURCE: https://github.com/VolkerMuehlhaus/gds2palace_ihp_sg13g2/blob/main/scripts/combine_extend_snp.py

# convert Palace output port-S.csv to Touchstone format,
# walk through directory and combine all excitation

# new version for new Palace output that creates multi excitations in one common output file
# updated 19-Oct-2025 Mue: support more than 9 ports
# updated 08-Nov-2025 Mue: added evaluation for optional port impedance file port_information.json that is created by new gds2palace code
# updated 13-Nov-2025 Mue: added simple de-embedding of parasitic port inductance (flat ribbon calculation)
# updated 26-Nov-2025 Mue: also read Elmer FEM files
# updated 12-Oct-2026 (upstream 34647982): port de-embedding cascaded all negative port
#   inductances at port 1 (none at the other ports); each port now gets its own value,
#   in port number order

import json
import math
import os
import re

import numpy as np
import skrf as rf
from skrf.network import connect

from orca.logger import logger

#: Filename suffix written for each touchstone_type, appended before the .sNp extension.
#: "all" writes every variant; the fully corrected one is treated as canonical.
TOUCHSTONE_SUFFIXES = {
    "normal": "",
    "dc": "_dc",
    "deembedded": "_deembedded",
    "dc_deembedded": "_dc_deembedded",
    "all": "_dc_deembedded",
}


def touchstone_filename(base_name: str, n_ports: int, touchstone_type: str) -> str:
    """
    Name of the Touchstone file written for a geometry.

    Args:
        base_name (str): Geometry name, with or without a file extension.
        n_ports (int): Number of ports, which sets the .sNp extension.
        touchstone_type (str): One of "all", "normal", "deembedded", "dc", "dc_deembedded".

    Returns:
        str: Filename such as "tf_octa_c_ports_3_dc_deembedded.s6p".
    """
    if touchstone_type not in TOUCHSTONE_SUFFIXES:
        raise ValueError(
            f"Invalid touchstone_type: {touchstone_type}. "
            f"Must be one of {sorted(TOUCHSTONE_SUFFIXES)}."
        )
    stem = os.path.splitext(base_name)[0]
    return f"{stem}{TOUCHSTONE_SUFFIXES[touchstone_type]}.s{n_ports}p"


def touchstone_type_of(filename: str) -> str:
    """
    The variant a Touchstone file written by :func:`touchstone_filename` holds, from its name.

    Args:
        filename (str): File name such as "tf_octa_c_ports_3_dc_deembedded.s6p".

    Returns:
        str: "dc_deembedded", "deembedded", "dc" or "normal".
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    # Longest suffix first: "_dc_deembedded" also ends in "_deembedded"
    for variant in ("dc_deembedded", "deembedded", "dc"):
        if stem.endswith(TOUCHSTONE_SUFFIXES[variant]):
            return variant
    return "normal"


def todb(x):
    return 20 * np.log10(np.abs(x))


def toangle(x):
    return -np.degrees(np.angle(x))


def parse_elmer_results(found_filename, freq, S_dB, S_arg):
    freq_unit = "GHz"

    names_filename = found_filename
    data_filename = names_filename.replace(".names", "")

    # Parse column names
    column_names = []
    with open(names_filename) as namesfile:
        for line in namesfile:
            if ":" in line and line.strip()[0].isdigit():
                parts = line.split(":")
                if len(parts) >= 3:
                    name = parts[2].strip()
                    column_names.append(name)

    cmf_names = [name for name in column_names if name.startswith("cmf")]
    count_cmf = len(cmf_names)
    num_ports = int(math.sqrt(count_cmf / 2))

    # find column with frequency
    omega_column = column_names.index("angular frequency")

    # find column with re{S11}
    if "cmf 11" in column_names:
        re_s11_column = column_names.index("cmf 11")
    else:
        re_s11_column = column_names.index("cmf 1 1")

    # find column with im{S11}
    if "cmf im 11" in column_names:
        im_s11_column = column_names.index("cmf im 11")
    else:
        im_s11_column = column_names.index("cmf im 1 1")

    if re_s11_column + num_ports**2 != im_s11_column:
        raise ValueError(
            f"{names_filename}: the number of S-parameter columns does not match the port count."
        )

    # read data file
    data = np.loadtxt(data_filename)

    # 2D data holds multiple frequencies, 1D data a single frequency point
    omegalist = data[:, omega_column] if data.ndim == 2 else [data[omega_column]]
    for omega in omegalist:
        freq.append(omega / (1e9 * 2 * math.pi))

    # -------------------------
    # Build S-matrices
    # -------------------------

    # loop over frequencies
    numfreq = len(omegalist)
    for f_index in range(numfreq):
        dB = {}
        arg = {}
        for m in range(num_ports):
            for n in range(num_ports):
                key = str(m + 1) + " " + str(n + 1)
                data_offset = m * num_ports + n
                if data.ndim == 2:
                    # more than 1 frequency point
                    real_part = data[f_index, re_s11_column + data_offset]
                    imag_part = data[f_index, im_s11_column + data_offset]
                else:
                    # single frequency data
                    real_part = data[re_s11_column + data_offset]
                    imag_part = data[im_s11_column + data_offset]

                Smn = real_part + 1j * imag_part
                dB[key] = todb(Smn)
                arg[key] = toangle(Smn)

        S_dB.append(dB)
        S_arg.append(arg)

    # set unit GHz
    freq_unit = "GHz"

    return num_ports, freq_unit


def parse_palace_csv(input_filename, freq, S_dB, S_arg):
    params = []

    with open(input_filename) as input_file:
        for line in input_file:
            aline = line.rstrip()
            aline = aline.replace(",", "")
            aline = aline.replace("(dB)", "")
            aline = aline.replace("(deg.)", "")

            dB = {}
            arg = {}

            # check if we have the header line
            if "Hz)" in aline:
                # get unit from header line
                items = aline.split()
                freq_unit = re.sub("[()]", "", items[1])

                # find what parameters we have in this line
                # items are like this:      |S[1][1]| arg(S[1][1])

                num_ports = 0

                for item in items:
                    if "|" in item:
                        Sxx = item.replace("|S", "")
                        Sxx = Sxx.replace("|", "")
                        # Sxx is like this: [1][1]'
                        Sxx = Sxx.replace("][", " ")
                        # Sxx is like this: [1 1]
                        Sxx = Sxx.replace("[", "")
                        Sxx = Sxx.replace("]", "")
                        # Sxx is like this: 1 1
                        params.append(str(Sxx))

                        # get port indices a and b from Sxx
                        splitted = Sxx.split()
                        a = int(splitted[0])
                        b = int(splitted[1])
                        num_ports = max(num_ports, a, b)

                logger.debug("Number of ports: %s", num_ports)

            else:
                # process data line
                items = aline.split()
                f = items[0]
                for param in params:
                    dB_index = 2 * params.index(param) + 1
                    arg_index = dB_index + 1

                    dB[param] = items[dB_index]
                    arg[param] = items[arg_index]

                    # do we already have the frequency point?
                    if f in freq:
                        f_index = freq.index(f)
                        dB_dict = S_dB[f_index]
                        arg_dict = S_arg[f_index]

                        dB_dict[param] = items[dB_index]
                        arg_dict[param] = items[arg_index]

                    else:
                        freq.append(f)
                        S_dB.append(dB)
                        S_arg.append(arg)

    input_file.close()
    return num_ports, freq_unit


# ---------------------------


def traverse_directories(path, level=0):
    found_datafiles = []
    try:
        items_in_path = os.listdir(path)
        for item in items_in_path:
            item_path = os.path.join(path, item)

            if os.path.isdir(item_path):
                found_datafiles.extend(traverse_directories(item_path, level + 1))
            elif item in ("port-S.csv", "scalar_results.names"):
                found_datafiles.append(item_path)

    except PermissionError:
        logger.debug(path + "[Permission Denied]")
    except FileNotFoundError:
        logger.debug(path + "[Not Found]")
    return found_datafiles


# ----------------------

# extrapolate down to DC


def extrapolate_to_DC(snp_filename):
    nw = rf.Network(snp_filename)

    returnval = ""
    # check if we have point below 1 GHz, otherwise exit
    if nw.frequency.npoints > 20:
        if nw.frequency.start <= 1e9:
            # extrapolate to DC. skrf takes the DC point from the first two frequencies
            # (linearly, in magnitude and phase) but then resamples the whole network onto
            # an even grid from DC, which would replace an uneven sweep (extra points near
            # DC) with interpolated values; only its DC point is kept.
            dc = nw.extrapolate_to_dc(kind="cubic", coords="polar")
            extrapolated = rf.Network(
                frequency=rf.Frequency.from_f(np.concatenate(([0.0], nw.f)), unit="Hz"),
                s=np.concatenate((dc.s[:1], nw.s)),
                z0=np.concatenate((nw.z0[:1], nw.z0)),
                name=nw.name,
            )
            filename, _ = os.path.splitext(snp_filename)
            out_filename = filename + "_dc"  # without extension
            extrapolated.comments = "DC point added by extrapolation"
            extrapolated.write_touchstone(out_filename, form="db", write_noise=True)
            returnval = out_filename
            logger.debug(f"Created file with DC extrapolation: {out_filename}")
        else:
            logger.debug("No data at low frequency, skipping DC extrapolation")
    else:
        logger.debug("Skipping DC extrapolation, not enough frequency points")
    # return empty string or filename of DC extrapolated data
    return returnval


# ----------------------

# optional de-embdedding of port inductance


def flat_strip_inductance(length, width, thickness, unit):
    """
    Flat Wire Inductor Calculator
    The original for this equation is by F.E. Terman and can be found in the Radio Engineers Handbook, McGraw-Hill, New York, 1945.
    """
    return (
        2e-7
        * length
        * unit
        * (
            math.log(2 * length / (width + thickness))
            + 0.5
            + 0.2235 * (width + thickness) / length
        )
    )


def port_deembedding(snp_filename, port_info_available, port_info_data):
    if port_info_available:
        logger.debug("Port de-embedding based on port geometry data")
        unit = port_info_data.get("unit", 1e-6)  # default dimension is micron

        # calculate parasitic port inductance for all ports
        Lport = {}
        portlist = port_info_data["ports"]
        for port in portlist:
            portnum = port.get("portnumber", None)
            length = port.get("length", None)
            width = port.get("width", None)
            if (length is not None) and (width is not None) and (portnum is not None):
                thickness = 0  # Palace ports are 2D sheets with no thickness
                L = flat_strip_inductance(length, width, thickness, unit)
                # store into dict for this port number, just in case the port numbers in the file are in wrong sorting order
                Lport[str(portnum)] = L

        # convert the dict with port L into a list, in port number order
        L_values = [-Lport[key] for key in sorted(Lport, key=int)]

        # load SnP data and apply negative series L at each port
        ntwk = rf.Network(snp_filename)
        freq = ntwk.frequency

        z0 = ntwk.z0.copy()

        for n, L in enumerate(L_values):
            logger.debug(f"Cascading L= {L * 1e12:.2f} pH at port {n + 1}")
            media = rf.media.DefinedGammaZ0(frequency=freq, z0=z0[:, n])
            # series inductor
            inductor = media.inductor(L=L)
            # cascade with the main network at port n
            # connect() puts the inductor's remaining port at index 0,
            # so move it back to index n to keep the original port order
            ntwk = connect(inductor, 1, ntwk, n)
            ntwk.renumber(list(range(n + 1)), [n, *range(n)])

        filename, _ = os.path.splitext(snp_filename)
        out_filename = filename + "_deembedded"  # without extension
        ntwk.comments = "De-embedded by adding negative series L at ports"
        ntwk.write_touchstone(out_filename, form="db", write_noise=True)
        logger.debug(f"Created file with de-embedding (cascaded negative port L): {out_filename}")
    else:
        logger.debug(
            "Skipping port de-embedding, not port geometry information available"
        )


def convert_to_touchstone(workdir, output_dir, touchstone_type: str):
    if touchstone_type not in ["all", "normal", "deembedded", "dc", "dc_deembedded"]:
        logger.error(
            f"Invalid touchstone_type: {touchstone_type}. Must be one of 'all', 'normal', 'deembedded', 'dc', 'dc_deembedded'."
        )
        return
    found_datafiles = traverse_directories(workdir)

    # evaluate the found data files
    for found_filename in found_datafiles:
        # Before we evaluate S-parameters, also check if we have a file port_information.json
        port_info_available = False
        # Get the directory two levels up
        two_up_dir = os.path.abspath(
            os.path.join(os.path.dirname(found_filename), "..", "..")
        )
        # Possible full filename for port_information.json
        port_info_filename = os.path.join(two_up_dir, "port_information.json")

        # Check if it exists
        if not os.path.isfile(port_info_filename):
            # let's try one level above
            one_up_dir = os.path.abspath(
                os.path.join(os.path.dirname(found_filename), "..")
            )
            # Possible full filename for port_information.json
            port_info_filename = os.path.join(one_up_dir, "port_information.json")

        # If we found the port file one or two levels above
        if os.path.isfile(port_info_filename):
            logger.debug(
                f"Found extra file with port information: {port_info_filename}"
            )

            # Load the JSON data
            with open(port_info_filename) as f:
                port_info_data = json.load(f)

            # One Z0 per port, in port number order (the order of the S-matrix). A port made of
            # several elements (a tube port) has one entry per element.
            Z0_by_port = {
                port.get("portnumber", 0): port["Z0"]
                for port in port_info_data.get("ports", [])
                if "Z0" in port
            }
            Z0_values = [Z0_by_port[number] for number in sorted(Z0_by_port)]
            logger.debug("Port Z0 values found: %s", Z0_values)

            # Touchstone option line: one value if all ports have the same Z0, otherwise one
            # value per port
            if not Z0_values:
                Z0_string = "50"
            elif all(Z0_values[0] == Z for Z in Z0_values):
                Z0_string = str(Z0_values[0])
            else:
                Z0_string = " ".join(str(Z) for Z in Z0_values)
            port_info_available = True
            logger.debug("Port impedance for Touchstone header: %s", Z0_string)

            # We might also get the model basename from the port information file.
            # This can be useful for Elmer files where the output file and directory
            # name is always "mesh"
            modelname_from_portinfo = port_info_data.get("name", "")

        else:
            Z0_string = "50"  # default
            modelname_from_portinfo = ""

        # data file items
        freq = []
        S_dB = []
        S_arg = []
        freq_unit = ""
        num_ports = 0

        if "port-S.csv" in found_filename:
            # Palace
            num_ports, freq_unit = parse_palace_csv(found_filename, freq, S_dB, S_arg)
        elif "scalar_results" in found_filename:
            # Elmer
            num_ports, freq_unit = parse_elmer_results(
                found_filename, freq, S_dB, S_arg
            )
        else:
            raise ValueError(
                f"{found_filename} is neither a Palace port-S.csv nor an Elmer scalar_results.names."
            )

        data_lines = []

        for frequency in freq:
            index = freq.index(frequency)
            data_line = [frequency]

            for i in range(1, num_ports + 1):
                for j in range(1, num_ports + 1):
                    # special case 2-port data: the output is S11 S21 S12 S22
                    param = f"{j} {i}" if num_ports == 2 else f"{i} {j}"

                    found_params = S_dB[index].keys()
                    # assume that we also have phase data then
                    if param in found_params:
                        Sij_dB = S_dB[index].get(param)
                        Sij_arg = S_arg[index].get(param)
                    else:
                        Sij_dB = 0.0
                        Sij_arg = 0.0
                    # write Sij data
                    data_line.append(Sij_dB)
                    data_line.append(Sij_arg)

            data_lines.append(data_line)

        # sort data_lines by frequency (first value)
        data_lines.sort(key=lambda x: float(x[0]))

        # get directory where port-S.csv file is stored
        data_path = os.path.dirname(found_filename)

        # get name of parent diretory, so that we can use it as filename for output
        splitpath = os.path.split(data_path)
        parentname = splitpath[1]

        # for Elmer, parent name might be "mesh", then we can try to get meaningful name
        # from port information file
        if parentname == "mesh" and modelname_from_portinfo != "":
            parentname = modelname_from_portinfo

        output_filename = parentname + ".s" + str(num_ports) + "p"
        output_filename = os.path.join(output_dir, output_filename)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        with open(output_filename, "w") as output_file:
            # write Touchstone header line
            output_file.write(f"#  {freq_unit.upper()} S DB R {Z0_string}\n")

            for data_line in data_lines:
                line = ""
                for value in data_line:
                    line = line + " " + str(value)
                output_file.write(line + "\n")

        logger.debug(
            f"Created combined S-parameter file for {num_ports} ports, filename: {output_filename}"
        )

        if not port_info_available:
            logger.warning(
                "NOTE: Port impedance not listed in Palace file, assuming 50 Ohm!"
            )
            logger.warning(
                "      If required, you can change that value in Touchstone file header!\n"
            )

        # try DC extrapolation
        dc_extrapolated_filename = ""
        if touchstone_type in ["all", "dc", "dc_deembedded"]:
            dc_extrapolated_filename = extrapolate_to_DC(output_filename)

        # try port-deembedding of port geometry information is available
        if port_info_available:
            if touchstone_type in ["all", "deembedded"]:
                port_deembedding(output_filename, port_info_available, port_info_data)
            if dc_extrapolated_filename != "":
                # we need to add file extension
                fn = dc_extrapolated_filename + ".s" + str(num_ports) + "p"
                if os.path.isfile(fn) and touchstone_type in ["all", "dc_deembedded"]:
                    port_deembedding(fn, port_info_available, port_info_data)
