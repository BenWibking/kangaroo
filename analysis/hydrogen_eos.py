"""H/He equilibrium EOS constants and AMReX expressions from QED VI §2.3."""

KPC_CM = 3.0856775814913673e21
M_U_G = 1.66053906660e-24
K_B_CGS = 1.380649e-16
GAMMA = 5 / 3
X_H = 10 / 14
Y_HE = 4 / 14


def electron_abundance_expression() -> str:
    """Return n_e/n_H for an AMReX expression over rho, eint, and temp in cgs."""
    mu_inv = f"({(GAMMA - 1) * M_U_G / K_B_CGS!r} * (eint / rho) / temp)"
    return f"(({mu_inv} - {Y_HE / 4!r}) / {X_H!r} - 1)"


def hi_fraction_expression() -> str:
    """Return the continuous atomic-H fraction for positive cgs EOS inputs."""
    return f"max(0, min(1, 1 - {electron_abundance_expression()}))"


def hi_mass_fraction_expression() -> str:
    """Return the estimated atomic hydrogen mass fraction of the bulk gas."""
    return f"{X_H!r} * {hi_fraction_expression()}"
