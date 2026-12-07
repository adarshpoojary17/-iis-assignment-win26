"""
Tutorial 4 - Part 4 (E12-E15): grasping, contact force transmission, compliance.
Run:  python e12_e15_grasping.py
"""
import numpy as np
from e5_e8_kinematics import ik_elbow, jacobian, fk, TARGET, L1, L2, LG
from e9_e11_dynamics import gravity_torques

G = 9.81
M = 1.06            # carton mass
W_M = 0.08          # carton width
MU_DRY, MU_WET = 0.35, 0.18
K_OBJ = 800.0       # N/m
DD_MAX = 0.030      # m
A_Y = 2.0           # m/s^2


def fn_min(mu, a):
    """Minimum normal force per finger:  2 mu Fn >= m (g + a)."""
    return M * (G + a) / (2.0 * mu)


def main():
    np.set_printoptions(precision=4, suppress=True)

    # ---------------- E12 ----------------
    print("=" * 70, "\nE12  Slip limit (dry carton)")
    W = M * G
    load = M * (G + A_Y)
    f12 = fn_min(MU_DRY, A_Y)
    print(f"weight m*g            = {W:.4f} N")
    print(f"required friction m(g+a) = {load:.4f} N (split over 2 pads: {load/2:.4f} N each)")
    print(f"Fn_min per finger     = {f12:.4f} N")
    print(f"static case (a = 0)   : {fn_min(MU_DRY, 0):.4f} N")

    # ---------------- E13 ----------------
    print("=" * 70, "\nE13  Admissible force corridor")
    fmax = K_OBJ * DD_MAX
    dd_min = f12 / K_OBJ
    print(f"Fn_min = {f12:.3f} N  -> indentation {dd_min*1000:.2f} mm per side")
    print(f"Fn_max = k * dd_max = {fmax:.3f} N -> indentation {DD_MAX*1000:.1f} mm per side")
    w_hi = W_M - 2 * dd_min
    w_lo = W_M - 2 * DD_MAX
    print(f"corridor [Fn_min, Fn_max] = [{f12:.2f}, {fmax:.2f}] N  (width {fmax-f12:.2f} N, "
          f"margin factor {fmax/f12:.2f})")
    print(f"closure width window w_grip = [{w_lo*1000:.1f}, {w_hi*1000:.2f}] mm "
          f"(= [{w_lo:.4f}, {w_hi:.4f}] m)")

    # ---------------- E14 ----------------
    print("=" * 70, "\nE14  Wet carton")
    f14 = fn_min(MU_WET, A_Y)
    print(f"Fn_min(wet, a=2)  = {f14:.4f} N  (dry: {f12:.4f} N, ratio {f14/f12:.3f})")
    print(f"required indentation = {f14/K_OBJ*1000:.2f} mm  vs allowed {DD_MAX*1000:.0f} mm")
    print(f"exceeds Fn_max ({fmax:.0f} N)? {f14 > fmax}   (excess {f14-fmax:.2f} N)")
    print(f"even static hold (a=0): Fn = {fn_min(MU_WET,0):.4f} N  -> exceeds limit: {fn_min(MU_WET,0) > fmax}")
    # what would be needed?
    mu_req = M * (G + A_Y) / (2 * fmax)
    print(f"friction needed to lift at a=2 within Fn_max: mu >= {mu_req:.4f}")
    mu_static = M * G / (2 * fmax)
    print(f"friction needed just to hold (a=0):          mu >= {mu_static:.4f}")
    a_max_wet = 2 * MU_WET * fmax / M - G
    print(f"max vertical acceleration with wet pads within Fn_max: {a_max_wet:.3f} m/s^2 (negative = cannot even hold)")
    m_max_wet = 2 * MU_WET * fmax / (G + A_Y)
    print(f"max liftable mass at a=2 with wet pads: {m_max_wet:.3f} kg")

    # ---------------- E15 ----------------
    print("=" * 70, "\nE15  Wrench transmission at the E6 grasp configuration")
    q, d, ok = ik_elbow(0.55, TARGET, 0.0, elbow_up=True)
    print("q (deg) =", np.degrees(q))
    J = jacobian(q)
    print("J(q) =\n", J)
    f_ext = np.array([0.0, -M * G, 0.0])
    d_tau = -J.T @ f_ext
    g_q = gravity_torques(q)
    tau_hold = g_q + d_tau
    print(f"f_ext = {f_ext}")
    print("delta_tau = -J^T f_ext =", d_tau, "N*m")
    print("   (= m*g * second row of J:", M * G, "*", J[1, :], ")")
    print("g(q) arm only (point-mass model) =", g_q, "N*m")
    print("tau_hold = g(q) + delta_tau        =", tau_hold, "N*m")
    print("check lever arms: shoulder->TCP horizontal =", fk(0.55, q)[0] - 0.70,
          "m ; elbow->TCP =", J[1, 1], "m ; wrist->TCP =", J[1, 2], "m")


if __name__ == "__main__":
    main()
