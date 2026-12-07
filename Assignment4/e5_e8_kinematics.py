"""
Tutorial 4 - Part 2 (E5-E8): 2D kinematics, Jacobian velocity control, singularity.
Run:  python e5_e8_kinematics.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- parameters (from the assignment) ----------------
L1, L2, LG = 0.45, 0.40, 0.12
SHOULDER_DX, SHOULDER_DY = 0.15, 0.45        # shoulder offset relative to base centre
X_BASE0 = 0.30
RW = 0.10                                     # wheel radius
TARGET = (1.48, 0.82)                         # milk carton centre (E6, E7)
TARGET_DEEP = (1.67, 0.45)                    # deeper milk carton (E8)


# ---------------- E5: forward kinematics ----------------
def fk(x_base, q):
    """Return [x_tcp, y_tcp, phi_g] for base position x_base and q=[q1,q2,q3] (rad)."""
    q1, q2, q3 = q
    xs, ys = x_base + SHOULDER_DX, SHOULDER_DY
    x = xs + L1 * np.cos(q1) + L2 * np.cos(q1 + q2) + LG * np.cos(q1 + q2 + q3)
    y = ys + L1 * np.sin(q1) + L2 * np.sin(q1 + q2) + LG * np.sin(q1 + q2 + q3)
    return np.array([x, y, q1 + q2 + q3])


def joint_positions(x_base, q):
    q1, q2, q3 = q
    p0 = np.array([x_base + SHOULDER_DX, SHOULDER_DY])
    p1 = p0 + L1 * np.array([np.cos(q1), np.sin(q1)])
    p2 = p1 + L2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)])
    p3 = p2 + LG * np.array([np.cos(q1 + q2 + q3), np.sin(q1 + q2 + q3)])
    return p0, p1, p2, p3


# ---------------- E6: inverse kinematics (2-link + wrist, phi_g prescribed) ----------------
def ik_elbow(x_base, target, phi_g=0.0, elbow_up=True):
    """Analytic IK. Returns (q, d, reachable). elbow_up -> q2 < 0."""
    xs, ys = x_base + SHOULDER_DX, SHOULDER_DY
    xw, yw = target[0] - LG * np.cos(phi_g), target[1] - LG * np.sin(phi_g)
    dx, dy = xw - xs, yw - ys
    d = np.hypot(dx, dy)
    c2 = (d**2 - L1**2 - L2**2) / (2 * L1 * L2)
    if abs(c2) > 1:
        return None, d, False
    q2 = -np.arccos(c2) if elbow_up else np.arccos(c2)
    q1 = np.arctan2(dy, dx) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q3 = phi_g - q1 - q2
    return np.array([q1, q2, q3]), d, True


# ---------------- E7: Jacobian ----------------
def jacobian(q):
    q1, q2, q3 = q
    s1, s12, s123 = np.sin(q1), np.sin(q1 + q2), np.sin(q1 + q2 + q3)
    c1, c12, c123 = np.cos(q1), np.cos(q1 + q2), np.cos(q1 + q2 + q3)
    return np.array([
        [-L1 * s1 - L2 * s12 - LG * s123, -L2 * s12 - LG * s123, -LG * s123],
        [ L1 * c1 + L2 * c12 + LG * c123,  L2 * c12 + LG * c123,  LG * c123],
        [1.0, 1.0, 1.0],
    ])


def deg(a):
    return np.degrees(a)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    np.set_printoptions(precision=4, suppress=True)

    # ---------- E5 ----------
    print("=" * 70, "\nE5  Forward kinematics sanity check")
    q_test = np.radians([30, -40, 10])
    print("q =", deg(q_test), "deg, x_base = 0.30  ->  [x, y, phi] =", fk(X_BASE0, q_test))
    print("Fully stretched q=0:", fk(X_BASE0, [0, 0, 0]), "(max reach from shoulder =",
          L1 + L2 + LG, "m)")

    # ---------- E6 ----------
    print("=" * 70, "\nE6  Inverse kinematics for horizontal grasp")
    xs, ys = X_BASE0 + SHOULDER_DX, SHOULDER_DY
    xw, yw = TARGET[0] - LG, TARGET[1]
    d0 = np.hypot(xw - xs, yw - ys)
    print(f"Base at 0.30: shoulder=({xs:.2f},{ys:.2f}), wrist target=({xw:.2f},{yw:.2f})")
    print(f"  required shoulder-wrist distance d = {d0:.4f} m;  L1+L2 = {L1+L2:.2f} m"
          f"  ->  reachable: {d0 <= L1 + L2}")

    xb1 = 0.55
    q_ik, d1, ok = ik_elbow(xb1, TARGET, 0.0, elbow_up=True)
    print(f"Base at 0.55: shoulder=(0.70,0.45), d = {d1:.4f} m, reachable: {ok}")
    print(f"  cos(q2) = {(d1**2 - L1**2 - L2**2)/(2*L1*L2):.4f}")
    print(f"  elbow-up  q1={deg(q_ik[0]):.3f}  q2={deg(q_ik[1]):.3f}  q3={deg(q_ik[2]):.3f}  [deg]")
    print(f"  in rad    q = {q_ik}")
    print("  FK check  :", fk(xb1, q_ik), "(target 1.48, 0.82, phi 0)")
    q_dn, _, _ = ik_elbow(xb1, TARGET, 0.0, elbow_up=False)
    print(f"  (elbow-down for comparison: {deg(q_dn)} deg)")

    # ---------- E7 ----------
    print("=" * 70, "\nE7  Jacobian and joint velocities")
    J = jacobian(q_ik)
    print("J(q) =\n", J)
    print("det(J) =", np.linalg.det(J), " (analytic: L1*L2*sin(q2) =",
          L1 * L2 * np.sin(q_ik[1]), ")")
    xdot = np.array([0.15, 0.0, 0.0])
    qdot = np.linalg.solve(J, xdot)
    print("qdot = J^-1 xdot =", qdot, "rad/s  =", deg(qdot), "deg/s")
    print("check J*qdot =", J @ qdot)

    # ---------- E8 ----------
    print("=" * 70, "\nE8  Singularity analysis and wheel compensation")
    xs, ys = X_BASE0 + SHOULDER_DX, SHOULDER_DY
    xw, yw = TARGET_DEEP[0] - LG, TARGET_DEEP[1]
    d = np.hypot(xw - xs, yw - ys)
    print(f"Base at 0.30: shoulder=({xs:.2f},{ys:.2f}), wrist target=({xw:.2f},{yw:.2f})")
    print(f"  required d = {d:.3f} m  vs  L1+L2 = {L1+L2:.2f} m  -> beyond the elbow-straight boundary")
    print(f"  full-stretch TCP (q=0): x = {fk(X_BASE0,[0,0,0])[0]:.3f} m ; carton at {TARGET_DEEP[0]} m "
          f"-> still {TARGET_DEEP[0]-fk(X_BASE0,[0,0,0])[0]:.3f} m short")
    q_sing = np.zeros(3)
    Js = jacobian(q_sing)
    print("J(q=0) =\n", Js)
    print("det J(q=0) =", np.linalg.det(Js), "| rank =", np.linalg.matrix_rank(Js))
    print("-> first row (x-velocity) is all zero: no joint motion can create vx")
    for eps in (1e-1, 1e-2, 1e-3):
        Jq = jacobian(np.array([0.0, eps, 0.0]))
        qd = np.linalg.solve(Jq, np.array([0.15, 0, 0]))
        print(f"  q2={eps:g} rad -> |qdot| for vx=0.15: {np.abs(qd).max():10.1f} rad/s")

    # comfortable posture: q2 = -45 deg, phi = 0
    q2 = np.radians(-45.0)
    d_new = np.sqrt(L1**2 + L2**2 + 2 * L1 * L2 * np.cos(q2))
    xs_new = xw - d_new                        # wrist and shoulder are both at y = 0.45
    xb_new = xs_new - SHOULDER_DX
    dxb = xb_new - X_BASE0
    dphi = dxb / RW
    q1 = -np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q3 = -q1 - q2
    print(f"With q2=-45 deg: required d = {d_new:.4f} m, shoulder x = {xs_new:.4f}")
    print(f"  base x_new = {xb_new:.4f} m,  delta_x_base = {dxb:.4f} m")
    print(f"  delta_phi_w = {dphi:.4f} rad = {deg(dphi):.2f} deg  ({dphi/(2*np.pi):.3f} rev)")
    q_new = np.array([q1, q2, q3])
    print(f"  q = {deg(q_new)} deg ; FK check: {fk(xb_new, q_new)}")
    print(f"  det J = {np.linalg.det(jacobian(q_new)):.4f}  (non-singular)")

    # ---------- figure ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (xb, q, tgt, title) in zip(axes, [
        (xb1, q_ik, TARGET, "E6: base at 0.55 m, elbow-up IK"),
        (xb_new, q_new, TARGET_DEEP, f"E8: base at {xb_new:.3f} m, q2=-45 deg"),
    ]):
        p = joint_positions(xb, q)
        ax.plot([pt[0] for pt in p], [pt[1] for pt in p], "o-", lw=3, color="tab:blue")
        ax.add_patch(plt.Rectangle((xb - 0.25, 0.10), 0.50, 0.25, fc="lightgray", ec="k"))
        ax.add_patch(plt.Circle((xb - 0.15, 0.10), 0.10, fc="none", ec="k"))
        ax.add_patch(plt.Circle((xb + 0.15, 0.10), 0.10, fc="none", ec="k"))
        ax.add_patch(plt.Rectangle((1.25, 0.0), 0.8, 0.72, fc="burlywood", ec="k"))
        ax.add_patch(plt.Rectangle((tgt[0] - 0.04, 0.72), 0.08, 0.20, fc="white", ec="r"))
        ax.plot(*tgt, "r*", ms=14)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(-0.1, 2.1)
        ax.set_ylim(-0.05, 1.5)
        ax.grid(alpha=0.3)
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    fig.tight_layout()
    path = os.path.join(out_dir, "e6_e8_arm_configurations.png")
    fig.savefig(path, dpi=130)
    print("saved figure:", path)


if __name__ == "__main__":
    main()
