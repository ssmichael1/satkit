# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Quaternions
#
# Quaternions are the standard way to represent 3D rotations in astrodynamics. Compared to Euler angles they avoid gimbal lock, and compared to rotation matrices they are more compact (4 numbers vs 9) and cheaper to compose. A unit quaternion $q = w + x\mathbf{i} + y\mathbf{j} + z\mathbf{k}$ encodes a rotation of angle $\theta$ about a unit axis $\hat{u}$ as:
#
# $$q = \cos\frac{\theta}{2} + \sin\frac{\theta}{2}\,(u_x\mathbf{i} + u_y\mathbf{j} + u_z\mathbf{k})$$
#
# In `satkit`, quaternions rotate vectors via the `*` operator: `q * v` applies the rotation encoded by `q` to the vector `v`.

# %% [markdown]
# ## Construction
#
# Quaternions can be created from axis-angle, principal axis rotations, rotation matrices, or by finding the rotation between two vectors.

# %%
import satkit as sk
import numpy as np
import math as m

# Identity quaternion (no rotation)
q_id = sk.quaternion()
print(f"Identity: w={q_id.w}, x={q_id.x}, y={q_id.y}, z={q_id.z}")

# Rotation about principal axes
q_x = sk.quaternion.rotx(m.radians(90))   # 90 deg about x-axis
q_y = sk.quaternion.roty(m.radians(45))   # 45 deg about y-axis
q_z = sk.quaternion.rotz(m.radians(30))   # 30 deg about z-axis

# Rotation about arbitrary axis
axis = np.array([1, 1, 1]) / np.sqrt(3)  # diagonal axis
q_arb = sk.quaternion.from_axis_angle(axis, m.radians(120))
print(f"\n120 deg about [1,1,1]: angle = {m.degrees(q_arb.angle):.1f} deg")
print(f"  axis = {q_arb.axis}")

# Rotation that takes one vector to another
v1 = np.array([1.0, 0.0, 0.0])
v2 = np.array([0.0, 1.0, 0.0])
q_between = sk.quaternion.rotation_between(v1, v2)
print(f"\nRotation from x to y: angle = {m.degrees(q_between.angle):.1f} deg")
print(f"  axis = {q_between.axis}")
print(f"  check: q * [1,0,0] = {q_between * v1}")

# %% [markdown]
# ## Applying Rotations
#
# The `*` operator rotates vectors. When two quaternions are multiplied, the rightmost rotation is applied first (same convention as rotation matrices).
#
# The rotation is a right-handed rotation **of the vector**: rotating $\hat{x}$ by 90° about $\hat{z}$ gives $\hat{y}$. Some attitude-control texts use the opposite convention, a rotation of the coordinate axes, which is the inverse; the conjugate `q.conj()` converts between the two.

# %%
import satkit as sk
import numpy as np
import math as m

v = np.array([1.0, 0.0, 0.0])

# Rotate x-hat by 90 deg about z: should give y-hat
q = sk.quaternion.rotz(m.radians(90))
print(f"Rz(90) * [1,0,0] = {q * v}")

# Composing rotations: first rotate 90 about z, then 90 about x
qx = sk.quaternion.rotx(m.radians(90))
qz = sk.quaternion.rotz(m.radians(90))
q_composed = qx * qz  # qz applied first, then qx
print(f"Rx(90) * Rz(90) * [1,0,0] = {q_composed * v}")

# Verify: step by step gives same result
v_step = qz * v      # [0, 1, 0]
v_step = qx * v_step  # [0, 0, 1]
print(f"Step by step:              {v_step}")

# Inverse rotation via conjugate
q = sk.quaternion.roty(m.radians(45))
v_rotated = q * v
v_back = q.conj() * v_rotated
print(f"\nRound-trip: {v} -> {v_rotated} -> {v_back}")

# %% [markdown]
# ## Conversion To/From Other Representations
#
# A quaternion converts to and from a rotation matrix (direction-cosine matrix), to roll, pitch and yaw angles, and to an axis and an angle. The matrix form is useful for interfacing with code that expects one; the axis-angle form is the easiest to interpret.

# %%
import satkit as sk
import numpy as np
import math as m

q = sk.quaternion.rotz(m.radians(30)) * sk.quaternion.roty(m.radians(20)) * sk.quaternion.rotx(m.radians(10))

# To rotation matrix (DCM)
R = q.to_rotation_matrix()
print("Rotation matrix:")
print(np.array2string(R, precision=4, suppress_small=True))

# Back from rotation matrix
q_from_R = sk.quaternion.from_rotation_matrix(R)
print(f"\nRound-trip angle error: {abs(q.angle - q_from_R.angle):.1e} rad")

# To Euler angles (roll, pitch, yaw) - intrinsic ZYX convention
roll, pitch, yaw = q.to_euler()
print(f"\nEuler angles (ZYX): roll={m.degrees(roll):.1f}, pitch={m.degrees(pitch):.1f}, yaw={m.degrees(yaw):.1f} deg")

# Axis-angle decomposition
print(f"\nAxis-angle: {m.degrees(q.angle):.2f} deg about {q.axis}")

# %% [markdown]
# ## SLERP: Smooth Interpolation
#
# Spherical Linear Interpolation (SLERP; [Shoemake 1985](../../guide/references/#shoemake1985)) produces smooth, constant-angular-velocity rotation between two orientations. This is essential for attitude interpolation — linear interpolation of Euler angles produces uneven motion and can fail near gimbal lock.

# %%
import satkit as sk
import numpy as np
import math as m
from pathlib import Path
import matplotlib.pyplot as plt

if Path("../satkit.mplstyle").is_file():
    import scienceplots  # register the documentation styles
    plt.style.use(["science", "no-latex", "../satkit.mplstyle"])
# %config InlineBackend.figure_formats = ['svg']

# Interpolate between two attitudes
q_start = sk.quaternion()  # identity
q_end = sk.quaternion.rotz(m.radians(120)) * sk.quaternion.rotx(m.radians(60))

fracs = np.linspace(0, 1, 50)
q_interp = [q_start.slerp(q_end, f) for f in fracs]

# Track where the x-axis points during the rotation
x_hat = np.array([1.0, 0.0, 0.0])
trajectories = np.array([q * x_hat for q in q_interp])

# Also track the rotation angle over time — should be linear for SLERP
angles = [q.angle for q in q_interp]

fig = plt.figure(figsize=(12, 5))

ax = fig.add_subplot(121, projection='3d')
ax.plot(trajectories[:, 0], trajectories[:, 1], trajectories[:, 2], 'o-', markersize=3)
ax.scatter(*trajectories[0], color='C2', s=80, zorder=5, label='Start')
ax.scatter(*trajectories[-1], color='C3', s=80, zorder=5, label='End')
# Draw unit sphere wireframe
u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
ax.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v),
                  color='gray', alpha=0.1, linewidth=0.5)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('SLERP Path of $\\hat{x}$ on Unit Sphere')
ax.legend()

ax2 = fig.add_subplot(122)
ax2.plot(fracs, np.degrees(angles))
ax2.set_xlabel('Interpolation Fraction')
ax2.set_ylabel('Rotation Angle [deg]')
ax2.set_title('SLERP Produces Constant Angular Rate')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Quaternions for Frame Rotations
#
# In satellite astrodynamics, the most common use of quaternions is rotating between coordinate frames. `satkit.frametransform.rotation(from_frame, to_frame, t)` returns the quaternion that takes a vector from one frame to another at time `t`; the per-pair functions like `qitrf2gcrf(t)` are also available.

# %%
import satkit as sk
import numpy as np

t = sk.time(2024, 6, 15, 12, 0, 0)

# A ground station in Boston
boston = sk.itrfcoord(latitude_deg=42.36, longitude_deg=-71.06, altitude=0)

# Position in ITRF (Earth-fixed, meters)
pos_itrf = boston.vector
print(f"Boston ITRF: [{pos_itrf[0]/1e3:.1f}, {pos_itrf[1]/1e3:.1f}, {pos_itrf[2]/1e3:.1f}] km")

# Rotate to GCRF (inertial). Keyword arguments at the call site make the
# source / destination direction explicit; positional args work too once
# the convention is clear.
q = sk.frametransform.rotation(from_frame=sk.frame.ITRF, to_frame=sk.frame.GCRF, time=t)
pos_gcrf = q * pos_itrf
print(f"Boston GCRF: [{pos_gcrf[0]/1e3:.1f}, {pos_gcrf[1]/1e3:.1f}, {pos_gcrf[2]/1e3:.1f}] km")

# The magnitude is preserved (rigid-body rotation)
print(f"\n|ITRF| = {np.linalg.norm(pos_itrf)/1e3:.3f} km")
print(f"|GCRF| = {np.linalg.norm(pos_gcrf)/1e3:.3f} km")

# Round-trip: ITRF -> GCRF -> ITRF
pos_back = q.conj() * pos_gcrf
print(f"\nRound-trip error: {np.linalg.norm(pos_back - pos_itrf):.2e} m")

# Local NED frame at Boston
q_ned = boston.qned2itrf
north_itrf = q_ned * np.array([1.0, 0.0, 0.0])  # north in ITRF
print(f"\nNorth direction at Boston (ITRF): {north_itrf}")

# %% [markdown]
# ## See Also
#
# - [`quaternion` reference](../../api/quaternion/)
# - [Frame Transforms reference](../../api/frametransform/)
# - [Coordinate Frames tutorial](../coordinate-frames/)
# - [Units and Conventions](../../getting-started/conventions/)
