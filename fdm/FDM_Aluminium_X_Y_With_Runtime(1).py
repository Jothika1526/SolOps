"""Aluminium-water FDM — independent forward simulation, X and Y export.

Original supplied STEP I-X structure is retained (200 spatial nodes, 8000
implicit steps, top convection, adiabatic bottom, original spectral table).
Inputs are exactly the seven X columns. Original X columns and the two independently
simulated Y columns are exported together. No reference workbook, lookup, output fitting, or
per-row correction is used. Outlet Temperature labels the spatially averaged
final fluid temperature; it is not a separately simulated flowing outlet.

Metallic aluminium properties at 300 K:
rho=2700 kg/m3, cp=903 J/(kg K), k=237 W/(m K).
Source: Moran et al., Fundamentals of Engineering Thermodynamics, table A-19:
https://engineering.purdue.edu/ME300/Spring%202020/ME%20300%20Property%20Table%209ed.pdf

Base paper: Sankar et al., Energy 320 (2025), 135212
https://doi.org/10.1016/j.energy.2025.135212
The paper itself uses silver, Maxwell conductivity, and mass flow rate
rather than this dataset's Time. Its equations do not establish the exact
settings used to produce the aluminium LHS-50 dataset.
Default conductivity is the supplied code's linear mixture; Maxwell is
available as the paper's alternative. Default glass transmissivity is 0.9
as supplied; the efficiency basis may be selected, with transmitted as the default for
comparison with the reference dataset (not the standard incident basis).
The original fixed extinction coefficients are retained as a provisional
assumption because aluminium-specific wavelength-dependent coefficients
were not provided. Consequently this is an aluminium adaptation, not a
validated reproduction of the guide's target dataset.
"""
import argparse
from time import perf_counter
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from scipy.linalg import solve_banded

INPUT_XLSX = Path(__file__).resolve().with_name("50_samples.xlsx")
INPUT_COLUMNS = ["VolumeFraction", "HeatFlux", "Height", "Time",
                 "InletTemperature", "AmbientTemperature", "ConvectionCoefficient"]

def run_fdm(row, make_plots=False, verbose=False, transmissivity=0.9, solver="banded", conductivity="linear", efficiency_basis="transmitted", volume_unit="fraction"):
    """Solve the original FDM structure with selectable material properties."""
    import contextlib
    import io
    with contextlib.redirect_stdout(None if not verbose else __import__("sys").stdout):

        import numpy as np
        import matplotlib.pyplot as plt

        # ============================================================
        # STEP I: PROBLEM DEFINITION
        # Direct absorption solar collector using a nanofluid
        # Transient 1-D heat transfer using the implicit method
        # ============================================================

        # ============================================================
        # STEP II: INITIALIZATION AND MODEL PARAMETERS
        # ============================================================

        n = 4 * 50                    # Number of nodes in y direction
        m = 23                        # Number of wavelength intervals
        y0 = 0.0                      # Top surface of collector (m)

        W = 3e-6                      # Upper wavelength limit (m)
        h = 6.6256e-34                # Planck's constant (J s)
        c = 2.9979e8                  # Speed of light (m/s)
        kb = 1.38e-23                 # Boltzmann constant (J/K)

        dw = W / 30                   # Wavelength step size (m)
        Temp = 5800                   # Sun temperature (K)

        D = 5e-9                      # Nanoparticle diameter (m)
        fv = float(row["VolumeFraction"])
        if volume_unit == "percent":
            fv /= 100.0
        elif volume_unit != "fraction":
            raise ValueError("Volume unit must be fraction or percent.")
        if not 0 <= fv <= 1:
            raise ValueError("Converted volume fraction must be in [0,1].")

        As = 1.0                      # Collector surface area (m^2)
        trans = float(transmissivity) # Original code assumes 0.9
        if not 0 < trans <= 1:
            raise ValueError("Transmissivity must be in (0, 1].")
        ref = 0.95                    # Bottom wall reflectivity

        H = float(row["Height"])# Collector height (m)
        dy = H / (n - 1)              # Spatial step size (m)

        # ============================================================
        # THERMAL PROPERTIES.
        # Metallic aluminium and water (original water constants).
        # ============================================================

        Isf = float(row["HeatFlux"])# Incident solar flux (W/m^2)

        k_w = 0.607                   # Water thermal conductivity (W/m K)
        k_C = 237.0                   # Aluminium thermal conductivity (W/m K)

        density_w = 997.0             # Water density (kg/m^3)
        cp_w = 4180.0                 # Water specific heat (J/kg K)

        density_C = 2700.0            # Aluminium density (kg/m^3)
        cp_c = 903.0                  # Aluminium specific heat (J/kg K)

        # Effective nanofluid properties
        if conductivity == "linear":
            k = fv * k_C + (1 - fv) * k_w
        elif conductivity == "maxwell":
            k = k_w * (k_C + 2*k_w + 2*fv*(k_C-k_w))/(k_C+2*k_w-fv*(k_C-k_w))
        else:
            raise ValueError("Unknown conductivity model.")

        density = fv * density_C + (1 - fv) * density_w

        cp = fv * cp_c + (1 - fv) * cp_w

        alpha = k / (density * cp)    # Thermal diffusivity (m^2/s)

        hs = float(row["ConvectionCoefficient"])# Top convection coefficient (W/m^2 K)
        Ts = float(row["AmbientTemperature"])# Surrounding temperature (deg C)
        Ti = float(row["InletTemperature"])# Initial fluid temperature (deg C)

        Bi = hs * dy / k              # Biot number

        time = float(row["Time"])# Total simulation time (s)
        p = 8000                      # Number of time steps
        dt = time / p                 # Time step (s)

        Fo = alpha * dt / dy**2       # Fourier number

        # ============================================================
        # EXTINCTION COEFFICIENT DATA
        # ============================================================

        K_t = np.array([
            298.5234, 287.5627, 277.1782, 267.2938, 258.6309,
            251.3527, 242.9385, 266.9179, 238.4252, 332.1105,
            332.2106, 831.6050, 714.5315, 810.1877, 779.2547,
            901.2966, 606.4487, 926.4480, 722.3713, 685.1309,
            654.1918, 659.0801, 656.2514
        ])

        # ============================================================
        # STEP III: SPECTRAL INTENSITY DISTRIBUTION
        # ============================================================

        # Wavelengths from 0.3 to 2.5 micrometres
        w = np.linspace(0.3e-6, 2.5e-6, m)

        # Planck's law: incident spectral intensity
        I0 = (
            2 * h * c**2
            / (w**5 * (np.exp(h * c / (w * kb * Temp)) - 1))
        )

        # Spatial coordinates, including half-cell boundaries
        y = np.zeros(n + 1)

        y[0] = y0
        y[1] = y0 + dy / 2

        for i in range(2, n):
            y[i] = y[i - 1] + dy

        y[n] = y[n - 1] + dy / 2

        # Spectral intensity through the nanofluid
        I = np.zeros((n + 1, m))

        for i in range(n + 1):
            I[i, :] = I0 * np.exp(-K_t * y[i])

        # Intensity reaching the bottom boundary
        I00 = I[-1, :].copy()

        # Reflected intensity distribution
        Int = np.zeros((n + 1, m))

        for i in range(n + 1):
            Int[i, :] = I00 * np.exp(-K_t * y[i])

        Intensity = np.flipud(Int)

        # ============================================================
        # STEP IV: ABSORBED HEAT GENERATION
        # ============================================================

        # Spectrally integrated intensity
        q = I @ w

        # Normalize heat flux to incident solar flux
        ss = Isf / q[0]

        # Heat flux after transmission through the glass
        Q = trans * ss * q

        # Reflected radiation contribution
        q1 = Intensity @ w

        Q1 = ref * trans * ss * q1

        # Heat absorbed in each control volume
        EE = Q[:-1] - Q[1:]
        EEE = Q1[1:] - Q1[:-1]

        E = EE + EEE

        # Internal heat generation (W/m^3)
        e = np.zeros(n)

        e[0] = E[0] / (dy / 2)
        e[1:n - 1] = E[1:n - 1] / dy
        e[n - 1] = E[n - 1] / (dy / 2)

        # ============================================================
        # STEP V: IMPLICIT FINITE-DIFFERENCE METHOD
        # ============================================================

        A = np.zeros((n, n))
        b = np.zeros(n)

        # Temperature at every spatial node and time step
        T = np.zeros((n, p + 1))

        # Initial temperature
        T[:, 0] = Ti

        # Top boundary: convection
        A[0, 0] = -1 - 2 * Fo - 2 * Fo * Bi
        A[0, 1] = 2 * Fo

        # Bottom boundary: adiabatic
        A[n - 1, n - 1] = -1 - 2 * Fo
        A[n - 1, n - 2] = 2 * Fo

        # Interior nodes
        for i in range(1, n - 1):
            A[i, i - 1] = Fo
            A[i, i] = -1 - 2 * Fo
            A[i, i + 1] = Fo

        # The matrix is tridiagonal and constant in time.
        # Banded storage uses the exact same A as the dense solver.
        ab = np.zeros((3, n))
        ab[0, 1:] = np.diag(A, 1)
        ab[1, :] = np.diag(A)
        ab[2, :-1] = np.diag(A, -1)
        for z in range(1, p + 1):

            # Top boundary
            b[0] = (
                -T[0, z - 1]
                - (e[0] * dy**2 * Fo) / k
                - 2 * Fo * Bi * Ts
            )

            # Bottom boundary
            b[n - 1] = (
                -T[n - 1, z - 1]
                - (e[n - 1] * dy**2 * Fo) / k
            )

            # Interior nodes
            b[1:n - 1] = (
                -T[1:n - 1, z - 1]
                - (e[1:n - 1] * dy**2 * Fo) / k
            )

            # Solve the implicit system
            if solver == "dense":
                T[:, z] = np.linalg.solve(A, b)
            elif solver == "banded":
                T[:, z] = solve_banded((1, 1), ab, b, check_finite=False)
            else:
                raise ValueError(f"Unknown solver: {solver}")

        # Spatial coordinates for the temperature field
        x = np.arange(n) * dy

        # Extract temperatures at selected time steps
        TT = T[:, ::40]

        # ============================================================
        # STEP VI: OPTICAL AND THERMAL EFFICIENCY
        # ============================================================

        if ref == 0:
            opteff = ((Q[0] - Q[n]) / Isf) * 100

        elif ref == 1:
            opteff = ((Q[0] - Q1[0]) / Isf) * 100

        else:
            opteff = (
                (Q[0] - (Q1[0] + (1 - ref) * Q[n]))
                / Isf
            ) * 100

        # Convective heat loss rate (W)
        Q_conv = hs * As * (T[0, -1] - Ts)

        # Total incident solar energy (J)
        QT = Isf * As * time

        # Final temperature profile
        Tout = T[:, -1]

        # Preserve the original MATLAB temperature averaging method
        ST = Tout[1:n - 1]
        STT = np.sum(ST)

        Tf = (
            (Tout[0] / 2) + STT + (Tout[-1] / 2)
        ) / (n - 1)

        # Stored thermal energy (J)
        QT1 = density * As * H * cp * (Tf - Ti)

        # Thermal efficiency
        incident_efficiency = (QT1 / QT) * 100
        transmitted_efficiency = (QT1 / (trans * QT)) * 100
        if efficiency_basis == "transmitted":
            theff = transmitted_efficiency
        elif efficiency_basis == "incident":
            theff = incident_efficiency
        else:
            raise ValueError("Unknown efficiency basis.")

        # Total absorbed heat generation rate (W)
        Q_int = Q[0] - Q[n]

        # Energy balance error (same definition as MATLAB)
        Error = ((time * As * Q_int) - (Q_conv + QT1)) / QT1 if QT1 else np.nan
        # Independent, dimensionally consistent discrete energy check.
        # Implicit temperatures at steps 1..p are used for convective energy.
        absorbed_energy = float(np.sum(E) * As * time)
        convection_energy = float(hs * As * dt * np.sum(T[0, 1:] - Ts))
        energy_residual = absorbed_energy - convection_energy - QT1
        corrected_energy_error = energy_residual / QT if QT else np.nan

        # ============================================================
        # STEP VII: DISPLAY RESULTS
        # ============================================================

        print("\n========== SOLAR COLLECTOR RESULTS ==========")

        print(f"Effective thermal conductivity : {k:.6f} W/m K")
        print(f"Effective density              : {density:.6f} kg/m^3")
        print(f"Effective specific heat        : {cp:.6f} J/kg K")
        print(f"Thermal diffusivity            : {alpha:.6e} m^2/s")
        print(f"Fourier number                 : {Fo:.6e}")
        print(f"Final average temperature      : {Tf:.6f} deg C")
        print(f"Optical efficiency              : {opteff:.6f} %")
        print(f"Thermal efficiency              : {theff:.6f} %")
        print(f"Convective heat loss            : {Q_conv:.6f} W")
        print(f"Stored thermal energy           : {QT1:.6f} J")
        print(f"Legacy energy balance error     : {Error:.6f}")
        print(f"Discrete energy balance residual: {energy_residual:.6e} J")
    if make_plots:
        # ============================================================
        # STEP VIII: PLOT SPECTRAL INTENSITY DISTRIBUTION
        # ============================================================

        plt.figure(figsize=(9, 6))

        # Convert wavelength to micrometres for plotting
        plt.plot(w * 1e6, I.T)

        plt.title("Spectral Intensity Distribution")
        plt.xlabel("Wavelength (µm)")
        plt.ylabel("Spectral intensity (W/m² per m)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # ============================================================
        # STEP IX: PLOT TEMPERATURE DISTRIBUTION
        # ============================================================

        plt.figure(figsize=(9, 6))

        # Plot the temperature profile at every time step
        plt.plot(T, x)

        plt.title("Temperature Distribution Within Nanofluid")
        plt.xlabel("Temperature (°C)")
        plt.ylabel("Height of the water sample (m)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # ============================================================
        # STEP X: PLOT SELECTED TEMPERATURE PROFILES
        # ============================================================

        plt.figure(figsize=(9, 6))

        time_points = np.arange(TT.shape[1]) * 40 * dt

        plt.plot(TT, x)

        plt.title("Temperature Profiles at Selected Time Steps")
        plt.xlabel("Temperature (°C)")
        plt.ylabel("Height of the water sample (m)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.show()
    return {
        "FDM Final Average Temperature": float(Tf),
        "FDM Thermal Efficiency": float(theff),
        "FDM Optical Efficiency": float(opteff),
        "FDM Thermal Efficiency (incident basis)": float(incident_efficiency),
        "FDM Thermal Efficiency (transmitted basis)": float(transmitted_efficiency),
        "FDM Efficiency Basis": efficiency_basis,
        "Material": "metallic aluminium",
        "Volume Fraction Used": fv,
        "Conductivity Model": conductivity,
        "Effective volumetric heat capacity (J/m3 K)": float(density * cp),
        "FDM Energy Balance Residual (J)": float(energy_residual),
        "FDM Energy Balance Error (incident fraction)": float(corrected_energy_error),
    }


def read_inputs(path, volume_unit="fraction"):
    data = pd.read_excel(path)
    data.columns = [" ".join(str(c).split()) for c in data.columns]
    if data.columns.duplicated().any():
        raise ValueError("Duplicate columns after normalizing column names.")
    missing = [c for c in INPUT_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    data[INPUT_COLUMNS] = data[INPUT_COLUMNS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data[INPUT_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Inputs contain missing or non-finite values.")
    upper = 100 if volume_unit == "percent" else 1
    if not data["VolumeFraction"].between(0, upper).all():
        raise ValueError(f"Volume fraction must be between 0 and {upper} for {volume_unit} units.")
    if (data[["Height", "HeatFlux", "Time"]] <= 0).any().any():
        raise ValueError("Height, HeatFlux, and Time must be positive.")
    if (data["ConvectionCoefficient"] < 0).any():
        raise ValueError("ConvectionCoefficient must be nonnegative.")
    if data.empty:
        raise ValueError("No input rows.")
    return data


def main():
    start_time = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=INPUT_XLSX)
    parser.add_argument("--output", type=Path, help="Output CSV or XLSX path")
    parser.add_argument("--transmissivity", type=float, default=0.9, help="Glass transmissivity; initial guide code 0.9")
    parser.add_argument("--volume-unit", choices=["fraction", "percent"], default="fraction")
    parser.add_argument("--conductivity", choices=["linear", "maxwell"], default="linear")
    parser.add_argument("--efficiency-basis", choices=["transmitted", "incident"], default="transmitted")
    parser.add_argument("--solver", choices=["banded", "dense"], default="banded")
    args = parser.parse_args()
    if not 0 < args.transmissivity <= 1:
        parser.error("transmissivity must be in (0, 1]")
    output = args.output or args.input.with_name("FDM_X_Y_Results.xlsx")
    if output.resolve() == args.input.resolve():
        parser.error("Output must not overwrite the source workbook.")
    data = read_inputs(args.input, args.volume_unit)
    print("Independent FDM forward solver; no lookup or Y-based correction.")
    print(f"Material=aluminium, conductivity={args.conductivity}, transmissivity={args.transmissivity}, efficiency basis={args.efficiency_basis}")
    results = []
    # Only seven X inputs passed to the simulator.
    for i, (_, row) in enumerate(data[INPUT_COLUMNS].iterrows(), 1):
        print(f"Running FDM: row {i}/{len(data)}", flush=True)
        results.append(run_fdm(row, transmissivity=args.transmissivity,
                               solver=args.solver, conductivity=args.conductivity,
                               efficiency_basis=args.efficiency_basis, volume_unit=args.volume_unit))
    # Export the original inputs and two independently calculated targets, in input row order.
    result = pd.DataFrame(results)[[
        "FDM Final Average Temperature", "FDM Thermal Efficiency"
    ]].rename(columns={
        "FDM Final Average Temperature": "Outlet Temperature",
        "FDM Thermal Efficiency": "Thermal Efficiency",
    })

    # Include the original serial number if supplied, but never copy reference Y columns.
    export_columns = (["S.NO"] if "S.NO" in data.columns else []) + INPUT_COLUMNS
    result = pd.concat([data[export_columns].reset_index(drop=True), result], axis=1)

    if output.suffix.lower() == ".xlsx":
        result.to_excel(output, index=False)
    elif output.suffix.lower() == ".csv":
        result.to_csv(output, index=False)
    else:
        parser.error("Output extension must be .csv or .xlsx")
    print(f"Saved {len(result)} rows to {output}")
    print("FDM predicts spatial average temperature, not physical flowing outlet temperature.")
    print("Reference results are not substituted for FDM-generated values.")
    if args.efficiency_basis == "transmitted":
        print("WARNING: Thermal Efficiency is relative to radiation transmitted through the glass, not total incident solar energy. Exact reference reproduction is unverified.")

    # Record total elapsed wall-clock runtime (including input and output I/O).
    total_runtime = perf_counter() - start_time
    runtime_message = f"Total run time: {total_runtime:.6f} seconds ({total_runtime / 60:.6f} minutes)"
    print(runtime_message)
    runtime_path = output.with_name(output.stem + "_runtime.txt")
    runtime_path.write_text(runtime_message + "\n", encoding="utf-8")
    print(f"Run time recorded in {runtime_path}")


if __name__ == "__main__":
    main()
