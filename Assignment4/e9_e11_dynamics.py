"""
Tutorial 4 - Part 3 (E9-E11): simplified planar dynamics  M(q) qdd + g(q) = tau
(no Coriolis/centrifugal, no viscous friction).
Run:  python e9_e11_dynamics.py
"""
import numpy as np

G = 9.81
L1, L2, LG = 0.45, 0.40, 0.12
M_BASE, M1, M2, MG = 25.0, 3.0, 2.0, 0.5
RW = 0.10


def gravity_torques(q):
    """Static gravity-holding torques with point masses at the distal end of each link."""
    q1, q2, q3 = q
    c1, c12, c123 = np.cos(q1), np.cos(q1 + q2), np.cos(q1 + q2 + q3)
    # horizontal lever arms of each point mass about each joint
    tau1 = G * (M1 * L1 * c1 + M2 * (L1 * c1 + L2 * c12) + MG * (L1 * c1 + L2 * c12 + LG * c123))
    tau2 = G * (M2 * L2 * c12 + MG * (L2 * c12 + LG * c123))
    tau3 = G * MG * LG * c123
    return np.array([tau1, tau2, tau3])


def main():
    # ---------------- E9: mobile base ----------------
    print("=" * 70, "\nE9  Mobile base")
    m_total = M_BASE + M1 + M2 + MG
    a_base = 0.8
    F_wheel = m_total * a_base
    tau_w = F_wheel * RW
    print(f"m_total = {m_total} kg")
    print(f"F_wheel = m_total * a = {F_wheel:.3f} N")
    print(f"tau_w   = F_wheel * r_w = {tau_w:.3f} N*m (total, both wheels together)")
    print(f"per wheel (2 driven wheels, equal share): {tau_w/2:.3f} N*m")

    # ---------------- E10: static gravity torques at q = 0 ----------------
    print("=" * 70, "\nE10  Static gravity torques at q = [0,0,0]")
    q0 = np.zeros(3)
    g0 = gravity_torques(q0)
    print("Lever arms: shoulder:", L1, L1 + L2, L1 + L2 + LG,
          "| elbow:", L2, L2 + LG, "| wrist:", LG)
    print(f"tau_g1 = g(m1 L1 + m2 (L1+L2) + mg (L1+L2+Lg)) = {g0[0]:.4f} N*m")
    print(f"tau_g2 = g(m2 L2 + mg (L2+Lg))                  = {g0[1]:.4f} N*m")
    print(f"tau_g3 = g mg Lg                                = {g0[2]:.4f} N*m")

    # ---------------- E11: dynamic torque at elbow ----------------
    print("=" * 70, "\nE11  Elbow torque under joint acceleration")
    I22 = M2 * L2**2 + MG * (L2 + LG) ** 2
    qdd2 = 1.5
    tau2 = I22 * qdd2 + g0[1]
    print(f"I22 = m2 L2^2 + mg (L2+Lg)^2 = {M2*L2**2:.4f} + {MG*(L2+LG)**2:.4f} = {I22:.4f} kg m^2")
    print(f"I22 * qdd2 = {I22*qdd2:.4f} N*m")
    print(f"tau_2 = I22*qdd2 + tau_g2 = {tau2:.4f} N*m")
    print(f"inertial share = {100*I22*qdd2/tau2:.1f} %, gravity share = {100*g0[1]/tau2:.1f} %")


if __name__ == "__main__":
    main()
