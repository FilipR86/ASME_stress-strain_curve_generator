"""
ASME Stress-Strain Curve Generator
ASME VIII Division 2, Annex 3-D stress-strain curve helper.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import Materials


APP_TITLE = "ASME Stress-Strain Curve Generator"
APP_SUBTITLE = "ASME VIII Division 2 (2025), Annex 3-D Strength Parameters"

UNIT_METRIC = "Metric (SI)"
UNIT_IMPERIAL = "Imperial (US customary)"

MPA_TO_PA = 1_000_000.0
KSI_TO_PA = 6_894_757.293168361


@dataclass(frozen=True)
class UnitConfig:
    stress_unit: str
    strain_unit: str
    default_e: float
    min_e: float
    max_e: float
    stress_round_base: float | None = None


UNIT_CONFIGS = {
    UNIT_METRIC: UnitConfig(
        stress_unit="MPa",
        strain_unit="mm/mm",
        default_e=200_000.0,
        min_e=100.0,
        max_e=1_000_000.0,
        stress_round_base=50.0,
    ),
    UNIT_IMPERIAL: UnitConfig(
        stress_unit="ksi",
        strain_unit="in/in",
        default_e=29_007.0,
        min_e=15.0,
        max_e=150_000.0,
        stress_round_base=None,
    ),
}


MATERIAL_TYPES = {
    "Ferritic Steel (carbon, low alloy, alloy, ferritic/martensitic stainless, iron-based age-hardening stainless)": 1,
    "Stainless steel and nickel-base alloys": 2,
    "Duplex stainless steel": 3,
    "Precipitation-hardening nickel-based austenitic alloys": 4,
    "Aluminium": 5,
    "Copper": 6,
    "Titanium and zirconium": 7,
}


@dataclass(frozen=True)
class Strengths:
    ys: float
    uts: float
    selected_material: str | None = None


@dataclass(frozen=True)
class CurveParameters:
    ys: float
    uts: float
    e: float
    material_id: int
    eys: float = 0.002


def get_material_table() -> dict[str, dict[str, list[float]]]:
    """Return material database from Materials.py, with a fallback for older files."""
    if hasattr(Materials, "MATERIAL_DATABASE"):
        return Materials.MATERIAL_DATABASE

    return {
        "ASTM": Materials.ASTM_SAE_MAT,
        "EN": Materials.EN_MAT,
        "JIS": Materials.JIS_MAT,
        "DIN": Materials.DIN_MAT,
        "BS": Materials.BS_MAT,
        "NF": Materials.NF_MAT,
        "UNI": Materials.UNI_MAT,
        "UNE": Materials.UNE_MAT,
        "SIS": Materials.SIS_MAT,
        "CSN": Materials.CSN_MAT,
        "ISO": Materials.ISO_MAT,
        "Other": Materials.OTHER_MAT,
    }


def validate_strengths(ys: float, uts: float) -> None:
    if ys <= 0 or uts <= 0:
        raise ValueError("Yield strength and ultimate tensile strength must both be greater than 0.")
    if uts <= ys:
        raise ValueError("Ultimate tensile strength must be greater than yield strength.")


def select_strengths(unit: str) -> Strengths:
    material_db = get_material_table()
    standards = list(material_db.keys()) + ["Custom"]

    standard = st.selectbox("Material standard", standards)

    if standard == "Custom":
        cfg = UNIT_CONFIGS[unit]
        ys = st.number_input(f"Yield Strength, YS [{cfg.stress_unit}]", min_value=0.0, value=240.0)
        uts = st.number_input(f"Ultimate Tensile Strength, UTS [{cfg.stress_unit}]", min_value=0.0, value=415.0)
        validate_strengths(ys, uts)
        return Strengths(ys=ys, uts=uts, selected_material="Custom")

    materials = material_db[standard]
    selected_material = st.selectbox("Material", list(materials.keys()))
    ys_mpa, uts_mpa, ys_ksi, uts_ksi = materials[selected_material]

    if unit == UNIT_METRIC:
        ys, uts = float(ys_mpa), float(uts_mpa)
    else:
        ys, uts = float(ys_ksi), float(uts_ksi)

    validate_strengths(ys, uts)
    return Strengths(ys=ys, uts=uts, selected_material=selected_material)


def table_3d1_parameters(material_id: int, r: float) -> tuple[float, float]:
    """Return m2 and ep from ASME VIII-2 Annex 3-D Table 3-D.1 logic."""
    formulas = {
        1: (0.6 * (1.0 - r), 2.0e-5),
        2: (0.75 * (1.0 - r), 2.0e-5),
        3: (0.7 * (0.95 - r), 2.0e-5),
        4: (1.09 * (0.93 - r), 2.0e-5),
        5: (0.52 * (0.98 - r), 5.0e-6),
        6: (0.5 * (1.0 - r), 5.0e-6),
        7: (0.5 * (0.98 - r), 2.0e-6),
    }
    m2, ep = formulas[material_id]
    if m2 <= 0:
        raise ValueError(
            "Calculated m2 is not positive. Check that the selected material type is valid for the YS/UTS ratio."
        )
    return m2, ep


def plastic_strain_at_true_stress(stress: float, params: CurveParameters) -> float:
    ys, uts, e, eys = params.ys, params.uts, params.e, params.eys
    r = ys / uts
    m2, ep = table_3d1_parameters(params.material_id, r)

    m1 = (math.log(r) + (ep - eys)) / math.log(math.log(1.0 + ep) / math.log(1.0 + eys))
    k = 1.5 * r**1.5 - 0.5 * r**2.5 - r**3.5
    a1 = ys * (1.0 + eys) / math.log(1.0 + eys) ** m1
    a2 = uts * math.exp(m2) / m2**m2

    e1 = (stress / a1) ** (1.0 / m1)
    e2 = (stress / a2) ** (1.0 / m2)
    h = 2.0 * (stress - (ys + k * (uts - ys))) / (k * (uts - ys))

    y1 = e1 * 0.5 * (1.0 - math.tanh(h))
    y2 = e2 * 0.5 * (1.0 + math.tanh(h))

    total_strain = stress / e if (y1 + y2) <= ep else stress / e + y1 + y2
    return total_strain - stress / e


def generate_curve(params: CurveParameters, unit: str, divisions: int) -> pd.DataFrame:
    cfg = UNIT_CONFIGS[unit]
    r = params.ys / params.uts
    m2, _ = table_3d1_parameters(params.material_id, r)
    true_uts = params.uts * math.exp(m2)

    # Start the curve at the actual yield stress so the displayed table,
    # plot, and ANSYS XML export all use the same first plasticity point:
    # true stress = YS, plastic strain = 0.
    stresses = np.linspace(params.ys, round(true_uts, 0), divisions)
    true_stress = [round(float(s), 0) for s in stresses]
    true_stress[0] = float(params.ys)

    plastic_strain = [round(plastic_strain_at_true_stress(s, params), 8) for s in true_stress]
    plastic_strain[0] = 0.0

    last_plastic_strain = 0.5 if plastic_strain[-1] <= 0.25 else 1.0
    true_stress.append(true_stress[-1])
    plastic_strain.append(last_plastic_strain)

    total_strain = np.array(plastic_strain) + np.array(true_stress) / params.e

    return pd.DataFrame(
        {
            f"Total Strain ({cfg.strain_unit})": total_strain,
            f"Plastic Strain ({cfg.strain_unit})": plastic_strain,
            f"True Stress ({cfg.stress_unit})": true_stress,
        }
    )


def stress_to_pa(value: float, unit: str) -> float:
    if unit == UNIT_METRIC:
        return float(value) * MPA_TO_PA
    return float(value) * KSI_TO_PA


def format_float_list(values: list[float], precision: int = 12) -> str:
    return ",".join(f"{float(value):.{precision}g}" for value in values)


def safe_file_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned.strip("_") or "material"


def find_column(df: pd.DataFrame, startswith: str) -> str:
    for column in df.columns:
        if column.startswith(startswith):
            return column
    raise KeyError(f"Could not find column starting with {startswith!r}.")


def hex_to_rgb(color_hex: str) -> tuple[int, int, int]:
    value = color_hex.lstrip("#")
    if len(value) != 6:
        return 69, 69, 178
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def set_parameter_data(root: ET.Element, property_id: str, parameter_id: str, data: str) -> None:
    path = f".//PropertyData[@property='{property_id}']/ParameterValue[@parameter='{parameter_id}']/Data"
    node = root.find(path)
    if node is None:
        raise ValueError(f"ANSYS XML template is missing {property_id}/{parameter_id}.")
    node.text = data


def set_repeated_variable_type(root: ET.Element, property_id: str, parameter_id: str, value: str, count: int) -> None:
    path = f".//PropertyData[@property='{property_id}']/ParameterValue[@parameter='{parameter_id}']/Qualifier[@name='Variable Type']"
    node = root.find(path)
    if node is None:
        raise ValueError(f"ANSYS XML template is missing Variable Type qualifier for {property_id}/{parameter_id}.")
    node.text = ",".join([value] * count)


def make_ansys_engineering_data_xml(
    *,
    df: pd.DataFrame,
    unit: str,
    material_name: str,
    description: str,
    e_modulus: float,
    poisson_ratio: float,
    ys: float,
    uts: float,
    color_rgb: tuple[int, int, int] = (69, 69, 178),
    use_exact_yield_first_point: bool = True,
) -> str:
    """Create ANSYS Engineering Data XML using a known-good exported XML as template.

    This intentionally preserves the full Metadata and default PropertyData structure from
    an Engineering Data export. Generating a reduced/minimal XML can trigger ANSYS import
    migration errors such as duplicate "Interpolation Options" variables.
    """
    template_path = Path(__file__).with_name("ansys_template.xml")
    if not template_path.exists():
        raise FileNotFoundError(
            "ansys_template.xml was not found next to app.py. Keep this template file in the same folder as the app."
        )

    root = ET.fromstring(template_path.read_text(encoding="utf-8"))

    name_node = root.find(".//Material/BulkDetails/Name")
    description_node = root.find(".//Material/BulkDetails/Description")
    class_node = root.find(".//Material/BulkDetails/Class/Name")
    if name_node is not None:
        name_node.text = material_name
    if description_node is not None:
        description_node.text = description
    if class_node is not None:
        class_node.text = "General"

    stress_col = find_column(df, "True Stress")
    plastic_col = find_column(df, "Plastic Strain")

    stresses_pa = [stress_to_pa(value, unit) for value in df[stress_col].tolist()]
    plastic_strains = [float(value) for value in df[plastic_col].tolist()]

    # Engineering Data multilinear isotropic hardening starts at yield stress
    # with zero plastic strain. This now matches the displayed table exactly.
    if use_exact_yield_first_point and stresses_pa:
        stresses_pa[0] = stress_to_pa(ys, unit)
        plastic_strains[0] = 0.0

    point_count = len(stresses_pa)
    temperature_values = [7.88860905221012e-31] * point_count

    e_pa = stress_to_pa(e_modulus, unit)
    ys_pa = stress_to_pa(ys, unit)
    uts_pa = stress_to_pa(uts, unit)
    bulk_modulus = e_pa / (3.0 * (1.0 - 2.0 * poisson_ratio))
    shear_modulus = e_pa / (2.0 * (1.0 + poisson_ratio))
    red, green, blue = color_rgb

    # Color
    set_parameter_data(root, "pr0", "pa0", f"{red}")
    set_parameter_data(root, "pr0", "pa1", f"{green}")
    set_parameter_data(root, "pr0", "pa2", f"{blue}")

    # Strengths
    set_parameter_data(root, "pr4", "pa9", f"{ys_pa:.12g}")
    set_parameter_data(root, "pr5", "pa10", f"{uts_pa:.12g}")

    # Elasticity
    set_parameter_data(root, "pr13", "pa25", f"{e_pa:.12g}")
    set_parameter_data(root, "pr13", "pa26", f"{poisson_ratio:.12g}")
    set_parameter_data(root, "pr13", "pa27", f"{bulk_modulus:.12g}")
    set_parameter_data(root, "pr13", "pa28", f"{shear_modulus:.12g}")

    # Multilinear isotropic hardening
    set_parameter_data(root, "pr16", "pa30", format_float_list(stresses_pa))
    set_parameter_data(root, "pr16", "pa31", format_float_list(plastic_strains))
    set_parameter_data(root, "pr16", "pa8", format_float_list(temperature_values))
    set_repeated_variable_type(root, "pr16", "pa30", "Dependent", point_count)
    set_repeated_variable_type(root, "pr16", "pa31", "Independent", point_count)
    set_repeated_variable_type(root, "pr16", "pa8", "Independent", point_count)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"

def plot_curve(df: pd.DataFrame) -> plt.Figure:
    stress_col = find_column(df, "True Stress")
    plastic_col = find_column(df, "Plastic Strain")

    fig, ax = plt.subplots()
    ax.plot(df[plastic_col], df[stress_col], linewidth=2)
    ax.set_xlabel(plastic_col)
    ax.set_ylabel(stress_col)
    ax.set_title("True Stress vs. Plastic Strain")
    ax.grid(True)
    return fig


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.subheader(APP_SUBTITLE)

    st.header("Inputs")

    unit = st.radio("Unit system", (UNIT_METRIC, UNIT_IMPERIAL), horizontal=True)
    cfg = UNIT_CONFIGS[unit]

    try:
        strengths = select_strengths(unit)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    material_type_label = st.selectbox("Material type", list(MATERIAL_TYPES.keys()))

    # Placed directly below Material type for a cleaner input flow.
    e_modulus = st.number_input(
        f"Elasticity modulus, E [{cfg.stress_unit}]",
        min_value=cfg.min_e,
        max_value=cfg.max_e,
        value=cfg.default_e,
    )
    poisson_ratio = st.number_input(
        "Poisson's ratio",
        min_value=0.0,
        max_value=0.49,
        value=0.30,
        step=0.01,
    )
    divisions = st.number_input(
        "Number of curve points",
        min_value=20,
        max_value=100,
        value=30,
        step=1,
    )

    st.divider()
    summary_cols = st.columns(4)
    summary_cols[0].metric("Selected material", strengths.selected_material or "Custom")
    summary_cols[1].metric("YS", f"{strengths.ys:g} {cfg.stress_unit}")
    summary_cols[2].metric("UTS", f"{strengths.uts:g} {cfg.stress_unit}")
    summary_cols[3].metric("E", f"{e_modulus:g} {cfg.stress_unit}")

    params = CurveParameters(
        ys=strengths.ys,
        uts=strengths.uts,
        e=float(e_modulus),
        material_id=MATERIAL_TYPES[material_type_label],
    )

    try:
        df = generate_curve(params=params, unit=unit, divisions=int(divisions))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    left, right = st.columns([1.1, 1.0])
    with left:
        st.dataframe(df, use_container_width=True, hide_index=True)
    with right:
        st.pyplot(plot_curve(df), use_container_width=True)

    st.header("Export")
    export_left, export_right = st.columns([1.0, 1.0])
    with export_left:
        default_material_name = strengths.selected_material or "Custom material"
        material_name = st.text_input("Material name", value=default_material_name)
    with export_right:
        material_color = st.color_picker("Material color", value="#4545B2")

    material_rgb = hex_to_rgb(material_color)

    try:
        ansys_xml = make_ansys_engineering_data_xml(
            df=df,
            unit=unit,
            material_name=material_name,
            description=(
                "Generated by ASME Stress-Strain Curve Generator. "
                "Isotropic hardening data from ASME VIII Division 2 Annex 3-D calculation."
            ),
            e_modulus=float(e_modulus),
            poisson_ratio=float(poisson_ratio),
            ys=strengths.ys,
            uts=strengths.uts,
            color_rgb=material_rgb,
            use_exact_yield_first_point=True,
        ).encode("utf-8")
    except (FileNotFoundError, ValueError, ET.ParseError) as exc:
        st.error(f"Could not create ANSYS XML export: {exc}")
        st.stop()

    st.download_button(
        "Download ANSYS Engineering Data XML",
        data=ansys_xml,
        file_name=f"{safe_file_stem(material_name)}_engineering_data.xml",
        mime="application/xml",
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
