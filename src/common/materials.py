"""Fixed paper material values. Lengths are mm, times s, temperatures K.

Diffusivity: mm²/s. Density: kg/mm³. Heat capacity: J/(kg K).
L0: mm³/(J s). Qg: J/mol. Gas constant: J/(mol K).
m_g: J/mm³. kappa_g: J/mm. Temperature fields: K.

IN718 was calibrated against AM-Bench. SS316L is the separate effective
parameter set used by the design runs, not the IN718 calibration result.
"""

IN718 = dict(
    thermal_diffusivity=3.2, density=8.19e-6, heat_capacity=435.0,
    ambient_temperature=300.0, solidus_temperature=1533.0,
    liquidus_temperature=1609.0, L0=3.5e12, Qg=1.4e5, gas_const=8.314,
    m_g=2.4e-4, kappa_g=2.77e-9,
)
SS316L = dict(
    thermal_diffusivity=5.2, density=8.0842e-6, heat_capacity=770.2,
    ambient_temperature=300.0, solidus_temperature=1650.0,
    liquidus_temperature=1723.0, L0=3.5e12, Qg=1.4e5, gas_const=8.3,
    m_g=1.2e-3, kappa_g=2.77e-10,
)

# Names retained by the scheduled-temperature kernel to preserve its arithmetic.
DENSITY_KG_PER_MM3 = SS316L["density"]
HEAT_CAPACITY_J_PER_KG_K = SS316L["heat_capacity"]
THERMAL_DIFFUSIVITY_MM2_PER_S = SS316L["thermal_diffusivity"]
AMBIENT_TEMPERATURE_K = SS316L["ambient_temperature"]
ABSORBED_POWER_FRACTION = 0.4
HEAT_AXES_MM = (0.05, 0.05, 0.07)
LASER_START_X_MM = 0.05
TRACK_LENGTH_MM = 0.4
DT_S = 2e-7
