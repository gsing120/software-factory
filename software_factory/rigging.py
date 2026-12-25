"""Wave 3 Skeletal Rigging: 65-Bone Humanoid Skeleton, Geodesic Skinning,
Dual-Quaternion Skinning + PSD, 52 ARKit/FACS 3D Blendshapes & Posing/IK.

Coordinate convention:
- Z-up right-handed space: +Z up, z=0 ground plane, -Y front/forward, +X character's left.
- glTF 2.0 inverse bind matrices are exported in Y-up space via (x, y, z) -> (x, z, -y)
  in 16-float column-major order.

Zero third-party runtime dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

from .mesh import Mesh, Tri, Vec

Quat = tuple[float, float, float, float]  # (w, x, y, z)
DualQuat = tuple[Quat, Quat]  # (real, dual)

HUMANOID_BONE_COUNT = 65

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Bone:
    name: str
    parent: str | None
    head: Vec
    tail: Vec
    roll_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parent": self.parent,
            "head": [round(self.head[0], 6), round(self.head[1], 6), round(self.head[2], 6)],
            "tail": [round(self.tail[0], 6), round(self.tail[1], 6), round(self.tail[2], 6)],
            "roll_deg": round(self.roll_deg, 4),
        }


@dataclass
class Skeleton:
    bones: list[Bone]
    inverse_bind_matrices: list[tuple[float, ...]]  # 16 floats per bone, col-major glTF Y-up space
    joint_index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.joint_index:
            self.joint_index = {bone.name: idx for idx, bone in enumerate(self.bones)}

    def parent_indices(self) -> list[int]:
        return [
            self.joint_index[b.parent] if b.parent is not None and b.parent in self.joint_index else -1
            for b in self.bones
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bone_count": len(self.bones),
            "bones": [
                {
                    "index": idx,
                    "parent_index": (
                        self.joint_index[b.parent]
                        if b.parent is not None and b.parent in self.joint_index
                        else -1
                    ),
                    **b.to_dict(),
                }
                for idx, b in enumerate(self.bones)
            ],
            "joint_index": dict(self.joint_index),
            "inverse_bind_matrices": [
                [round(v, 6) for v in mat] for mat in self.inverse_bind_matrices
            ],
        }


@dataclass
class PoseSpec:
    name: str
    root_translation: Vec = (0.0, 0.0, 0.0)
    bone_rotations_deg: dict[str, Vec] = field(default_factory=dict)
    facs_weights: dict[str, float] = field(default_factory=dict)
    gaze_target: Vec | None = None


# ---------------------------------------------------------------------------
# Vector, Quaternion & Dual-Quaternion Math
# ---------------------------------------------------------------------------


def _v_add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_len(a: Vec) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_norm(a: Vec, fallback: Vec = (0.0, 0.0, 1.0)) -> Vec:
    length = _v_len(a)
    if length < 1e-12:
        return fallback
    inv = 1.0 / length
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def quat_norm(q: Quat) -> Quat:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / n
    return (w * inv, x * inv, y * inv, z * inv)


def quat_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_from_euler_deg(rx: float, ry: float, rz: float) -> Quat:
    """Create unit quaternion from XYZ Euler angles in degrees (q = qz * qy * qx)."""
    hx = math.radians(rx) * 0.5
    hy = math.radians(ry) * 0.5
    hz = math.radians(rz) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    # qz * qy * qx
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    return quat_norm((w, x, y, z))


def quat_rotate(q: Quat, v: Vec) -> Vec:
    """Rotate 3D vector v by unit quaternion q."""
    w, qx, qy, qz = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


def dual_quat_from_rt(q: Quat, t: Vec) -> DualQuat:
    """Construct a unit dual quaternion from rotation quaternion q and translation t."""
    qr = quat_norm(q)
    tx, ty, tz = t
    rw, rx, ry, rz = qr
    # qd = 0.5 * (0, tx, ty, tz) * qr
    qd = (
        0.5 * (-tx * rx - ty * ry - tz * rz),
        0.5 * (tx * rw + ty * rz - tz * ry),
        0.5 * (-tx * rz + ty * rw + tz * rx),
        0.5 * (tx * ry - ty * rx + tz * rw),
    )
    return (qr, qd)


def dqs_blend_and_transform(
    v: Vec,
    joints: tuple[int, int, int, int],
    weights: tuple[float, float, float, float],
    skin_dqs: list[DualQuat],
) -> Vec:
    """Blend up to 4 bone dual quaternions (DLB with antipodality handling) and transform v."""
    j0 = joints[0]
    ref_r = skin_dqs[j0][0]
    ref_w, ref_x, ref_y, ref_z = ref_r

    brw = brx = bry = brz = 0.0
    bdw = bdx = bdy = bdz = 0.0

    for k in range(4):
        w = weights[k]
        if w <= 0.0:
            continue
        qr, qd = skin_dqs[joints[k]]
        # Shortest-path antipodality check
        if ref_w * qr[0] + ref_x * qr[1] + ref_y * qr[2] + ref_z * qr[3] < 0.0:
            w = -w
        brw += w * qr[0]
        brx += w * qr[1]
        bry += w * qr[2]
        brz += w * qr[3]
        bdw += w * qd[0]
        bdx += w * qd[1]
        bdy += w * qd[2]
        bdz += w * qd[3]

    norm_r = math.sqrt(brw * brw + brx * brx + bry * bry + brz * brz)
    if norm_r < 1e-12:
        return v
    inv_r = 1.0 / norm_r
    rw = brw * inv_r
    rx = brx * inv_r
    ry = bry * inv_r
    rz = brz * inv_r

    dw = bdw * inv_r
    dx = bdx * inv_r
    dy = bdy * inv_r
    dz = bdz * inv_r

    # Orthogonalize dual part against real part for exact unit dual quaternion
    d_dot = rw * dw + rx * dx + ry * dy + rz * dz
    dw -= d_dot * rw
    dx -= d_dot * rx
    dy -= d_dot * ry
    dz -= d_dot * rz

    # Recover translation t = 2 * qd * conj(qr) (vector part)
    tx = 2.0 * (-dw * rx + dx * rw - dy * rz + dz * ry)
    ty = 2.0 * (-dw * ry + dy * rw + dx * rz - dz * rx)
    tz = 2.0 * (-dw * rz + dz * rw - dx * ry + dy * rx)

    # Rotate v by qr and add t
    vx, vy, vz = v
    cx = 2.0 * (ry * vz - rz * vy)
    cy = 2.0 * (rz * vx - rx * vz)
    cz = 2.0 * (rx * vy - ry * vx)
    return (
        vx + rw * cx + (ry * cz - rz * cy) + tx,
        vy + rw * cy + (rz * cx - rx * cz) + ty,
        vz + rw * cz + (rx * cy - ry * cx) + tz,
    )


# ---------------------------------------------------------------------------
# Landmark / Anchor Helpers
# ---------------------------------------------------------------------------


def _landmark_z(landmarks_z: dict[str, float] | None, keys: tuple[str, ...], default: float) -> float:
    if not landmarks_z:
        return default
    for k in keys:
        if k in landmarks_z and isinstance(landmarks_z[k], (int, float)):
            return float(landmarks_z[k])
    return default


def _anchor_vec(anchors: dict[str, Any] | None, keys: tuple[str, ...], default: Vec) -> Vec:
    if not anchors:
        return default
    for k in keys:
        val = anchors.get(k)
        if isinstance(val, (tuple, list)) and len(val) >= 3:
            if all(isinstance(c, (int, float)) for c in val[:3]):
                return (float(val[0]), float(val[1]), float(val[2]))
    return default


def _gltf_ibm_from_zup_head(head: Vec) -> tuple[float, ...]:
    """Column-major 4x4 inverse bind matrix T(-head_yup) in glTF Y-up space.

    Z-up (x, y, z) maps to glTF Y-up (x, z, -y).
    Pure inverse translation has col 3 = (-x, -z, +y, 1.0).
    """
    hx, hy, hz = head
    return (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        -hx, -hz, hy, 1.0,
    )


# ---------------------------------------------------------------------------
# 65-Bone Standard Humanoid Skeleton
# ---------------------------------------------------------------------------


def build_humanoid_skeleton(
    *,
    height: float = 1.74,
    shoulder_width: float = 1.0,
    head_size: float = 1.0,
    landmarks_z: dict[str, float] | None = None,
    anchors: dict[str, Any] | None = None,
) -> Skeleton:
    """Build a 65-bone humanoid skeleton in Z-up space (+Z up, -Y front, +X left).

    Bones are strictly ordered parent-before-child:
    - Axial (11): root, pelvis, spine_1..3, neck_1..2, head, jaw, eye_l, eye_r
    - Facial extras (6): upper_eyelid_l/r, lower_eyelid_l/r, tongue_1, tongue_2
    - Arms (8): clavicle_l/r, upper_arm_l/r, forearm_l/r, hand_l/r
    - Fingers (30): {thumb,index,middle,ring,pinky}_{1,2,3}_{l,r}
    - Hips + Legs (10): hips_l/r, thigh_l/r, shin_l/r, foot_l/r, toe_l/r
    Total = 65 bones.
    """
    H = max(float(height), 0.2)
    sw = max(float(shoulder_width), 0.3)
    hs = max(float(head_size), 0.3)

    # Resolve vertical landmarks (Z-up, ground=0)
    z_ankle = _landmark_z(landmarks_z, ("ankle", "ankles"), 0.045 * H)
    z_knee = _landmark_z(landmarks_z, ("knee", "knees"), 0.285 * H)
    z_pelvis = _landmark_z(landmarks_z, ("pelvis", "hip", "hips"), 0.525 * H)
    z_waist = _landmark_z(landmarks_z, ("waist", "navel", "spine_1"), 0.605 * H)
    z_chest = _landmark_z(landmarks_z, ("chest", "sternum", "spine_3"), 0.735 * H)
    z_shoulder = _landmark_z(landmarks_z, ("shoulder", "shoulders"), 0.818 * H)
    z_neck_base = _landmark_z(landmarks_z, ("neck_base", "neck", "clavicle"), 0.835 * H)
    z_chin = _landmark_z(landmarks_z, ("chin", "jaw"), 0.875 * H)
    z_mouth = _landmark_z(landmarks_z, ("mouth", "lips"), 0.900 * H)
    z_eye = _landmark_z(landmarks_z, ("eye", "eyes"), 0.942 * H)
    z_crown = _landmark_z(landmarks_z, ("crown", "top", "head_top"), 1.000 * H)

    z_spine_2 = 0.5 * (z_waist + z_chest)
    z_neck_mid = 0.5 * (z_neck_base + z_chin)
    z_head_base = z_chin + 0.25 * (z_eye - z_chin)

    # Axial spine & head points
    pelvis_head = _anchor_vec(anchors, ("pelvis", "hips_center"), (0.0, 0.0, z_pelvis))
    spine1_head = (0.0, 0.004 * H, z_waist)
    spine2_head = (0.0, 0.008 * H, z_spine_2)
    spine3_head = (0.0, 0.006 * H, z_chest)
    neck1_head = (0.0, 0.004 * H, z_neck_base)
    neck2_head = (0.0, 0.002 * H, z_neck_mid)
    head_head = _anchor_vec(anchors, ("head_base", "head"), (0.0, 0.0, z_head_base))
    head_tail = (0.0, 0.0, z_crown)

    # Facial anchors
    eye_x = 0.019 * H * hs
    eye_y = -0.046 * H * hs
    eye_l_head = _anchor_vec(anchors, ("eye_l", "left_eye"), (eye_x, eye_y, z_eye))
    eye_r_head = _anchor_vec(anchors, ("eye_r", "right_eye"), (-eye_x, eye_y, z_eye))
    eye_len = 0.014 * H * hs

    jaw_head = _anchor_vec(
        anchors, ("jaw", "jaw_pivot"), (0.0, -0.016 * H * hs, z_mouth + 0.008 * H * hs)
    )
    jaw_tail = _anchor_vec(
        anchors, ("chin", "jaw_tip"), (0.0, -0.054 * H * hs, z_chin)
    )

    lid_dz = 0.005 * H * hs
    lid_len = 0.010 * H * hs
    tongue1_head = (0.0, -0.024 * H * hs, z_mouth - 0.004 * H * hs)
    tongue2_head = (0.0, -0.039 * H * hs, z_mouth - 0.004 * H * hs)
    tongue2_tail = (0.0, -0.052 * H * hs, z_mouth - 0.005 * H * hs)

    bones: list[Bone] = [
        # --- Axial (11) ---
        Bone("root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.05 * H)),
        Bone("pelvis", "root", pelvis_head, spine1_head),
        Bone("spine_1", "pelvis", spine1_head, spine2_head),
        Bone("spine_2", "spine_1", spine2_head, spine3_head),
        Bone("spine_3", "spine_2", spine3_head, neck1_head),
        Bone("neck_1", "spine_3", neck1_head, neck2_head),
        Bone("neck_2", "neck_1", neck2_head, head_head),
        Bone("head", "neck_2", head_head, head_tail),
        Bone("jaw", "head", jaw_head, jaw_tail),
        Bone("eye_l", "head", eye_l_head, _v_add(eye_l_head, (0.0, -eye_len, 0.0))),
        Bone("eye_r", "head", eye_r_head, _v_add(eye_r_head, (0.0, -eye_len, 0.0))),
        # --- Facial extras (6) ---
        Bone(
            "upper_eyelid_l",
            "head",
            _v_add(eye_l_head, (0.0, 0.0, lid_dz)),
            _v_add(eye_l_head, (0.0, -lid_len, lid_dz)),
        ),
        Bone(
            "upper_eyelid_r",
            "head",
            _v_add(eye_r_head, (0.0, 0.0, lid_dz)),
            _v_add(eye_r_head, (0.0, -lid_len, lid_dz)),
        ),
        Bone(
            "lower_eyelid_l",
            "head",
            _v_add(eye_l_head, (0.0, 0.0, -lid_dz)),
            _v_add(eye_l_head, (0.0, -lid_len, -lid_dz)),
        ),
        Bone(
            "lower_eyelid_r",
            "head",
            _v_add(eye_r_head, (0.0, 0.0, -lid_dz)),
            _v_add(eye_r_head, (0.0, -lid_len, -lid_dz)),
        ),
        Bone("tongue_1", "jaw", tongue1_head, tongue2_head),
        Bone("tongue_2", "tongue_1", tongue2_head, tongue2_tail),
    ]

    # --- Arms (8) + Fingers (30) ---
    arm_data: dict[str, tuple[Vec, Vec, Vec]] = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        side_word = "left" if side == "l" else "right"
        clav_head = _anchor_vec(
            anchors,
            (f"clavicle_{side}", f"{side_word}_clavicle"),
            (sgn * 0.024 * H * sw, -0.018 * H, z_neck_base - 0.008 * H),
        )
        shoulder_pt = _anchor_vec(
            anchors,
            (f"shoulder_{side}", f"{side_word}_shoulder"),
            (sgn * 0.115 * H * sw, 0.004 * H, z_shoulder),
        )
        elbow_pt = _anchor_vec(
            anchors,
            (f"elbow_{side}", f"{side_word}_elbow"),
            (shoulder_pt[0] + sgn * 0.102 * H, 0.016 * H, z_shoulder - 0.145 * H),
        )
        wrist_pt = _anchor_vec(
            anchors,
            (f"wrist_{side}", f"{side_word}_wrist"),
            (elbow_pt[0] + sgn * 0.088 * H, -0.006 * H, elbow_pt[2] - 0.128 * H),
        )
        arm_dir = _v_norm(_v_sub(wrist_pt, elbow_pt), (sgn * 0.56, -0.08, -0.82))
        hand_tail = _v_add(wrist_pt, _v_scale(arm_dir, 0.048 * H))

        bones.extend(
            [
                Bone(f"clavicle_{side}", "spine_3", clav_head, shoulder_pt),
                Bone(f"upper_arm_{side}", f"clavicle_{side}", shoulder_pt, elbow_pt),
                Bone(f"forearm_{side}", f"upper_arm_{side}", elbow_pt, wrist_pt),
                Bone(f"hand_{side}", f"forearm_{side}", wrist_pt, hand_tail),
            ]
        )
        arm_data[side] = (wrist_pt, hand_tail, arm_dir)

    # Fingers: 5 fingers * 3 phalanges * 2 sides = 30 bones
    # Local palm basis: along = arm_dir, forward = (0, -1, 0) orthogonalized
    finger_specs = (
        # (name, palm_along_frac, anterior_y_off, lateral_x_off, phalanx_lengths_H)
        ("thumb", 0.35, -0.020, -0.006, (0.018, 0.015, 0.012)),
        ("index", 0.96, -0.016, 0.000, (0.020, 0.014, 0.011)),
        ("middle", 1.00, -0.005, 0.002, (0.022, 0.015, 0.012)),
        ("ring", 0.96, 0.006, 0.001, (0.020, 0.014, 0.011)),
        ("pinky", 0.90, 0.016, -0.001, (0.016, 0.011, 0.009)),
    )
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        wrist_pt, hand_tail, arm_dir = arm_data[side]
        palm_len = _v_len(_v_sub(hand_tail, wrist_pt))
        for finger, palm_frac, ant_off, lat_off, seg_lens in finger_specs:
            base = _v_add(wrist_pt, _v_scale(arm_dir, palm_len * palm_frac))
            base = _v_add(base, (sgn * lat_off * H, ant_off * H, 0.0))
            if finger == "thumb":
                f_dir = _v_norm((arm_dir[0] * 0.55, -0.68, arm_dir[2] * 0.72), arm_dir)
            else:
                f_dir = arm_dir
            cur_head = base
            prev_parent = f"hand_{side}"
            for seg_idx, seg_len_h in enumerate(seg_lens, start=1):
                cur_tail = _v_add(cur_head, _v_scale(f_dir, seg_len_h * H))
                b_name = f"{finger}_{seg_idx}_{side}"
                bones.append(Bone(b_name, prev_parent, cur_head, cur_tail))
                prev_parent = b_name
                cur_head = cur_tail

    # --- Hips (2) + Legs (8) = 10 bones ---
    hip_x = 0.056 * H
    z_hip_joint = z_pelvis - 0.025 * H
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        side_word = "left" if side == "l" else "right"
        hip_pt = _anchor_vec(
            anchors,
            (f"hip_{side}", f"{side_word}_hip"),
            (sgn * hip_x, 0.0, z_hip_joint),
        )
        knee_pt = _anchor_vec(
            anchors,
            (f"knee_{side}", f"{side_word}_knee"),
            (sgn * hip_x * 0.95, -0.008 * H, z_knee),
        )
        ankle_pt = _anchor_vec(
            anchors,
            (f"ankle_{side}", f"{side_word}_ankle"),
            (sgn * hip_x * 0.92, 0.006 * H, z_ankle),
        )
        foot_ball = _anchor_vec(
            anchors,
            (f"foot_{side}", f"{side_word}_foot"),
            (sgn * hip_x * 0.95, -0.070 * H, 0.014 * H),
        )
        toe_tip = _anchor_vec(
            anchors,
            (f"toe_{side}", f"{side_word}_toe"),
            (sgn * hip_x * 0.95, -0.112 * H, 0.010 * H),
        )
        bones.extend(
            [
                Bone(f"hips_{side}", "pelvis", pelvis_head, hip_pt),
                Bone(f"thigh_{side}", f"hips_{side}", hip_pt, knee_pt),
                Bone(f"shin_{side}", f"thigh_{side}", knee_pt, ankle_pt),
                Bone(f"foot_{side}", f"shin_{side}", ankle_pt, foot_ball),
                Bone(f"toe_{side}", f"foot_{side}", foot_ball, toe_tip),
            ]
        )

    assert len(bones) == HUMANOID_BONE_COUNT, f"Expected {HUMANOID_BONE_COUNT} bones, got {len(bones)}"
    ibms = [_gltf_ibm_from_zup_head(b.head) for b in bones]
    joint_index = {b.name: idx for idx, b in enumerate(bones)}
    return Skeleton(bones=bones, inverse_bind_matrices=ibms, joint_index=joint_index)


# ---------------------------------------------------------------------------
# Geodesic / Heat Skin Weighting
# ---------------------------------------------------------------------------


def _bone_side(name: str) -> int:
    if name.endswith("_l"):
        return 1
    if name.endswith("_r"):
        return -1
    return 0


def _bone_region_and_sigma(name: str, scale: float) -> tuple[str, float]:
    """Classify bone anatomical region and heat-kernel sigma (meters)."""
    if name == "root":
        return ("root", 0.02 * scale)
    if name in ("pelvis", "spine_1", "spine_2", "spine_3"):
        return ("torso", 0.095 * scale)
    if name.startswith("hips_"):
        return ("torso", 0.075 * scale)
    if name.startswith("neck_"):
        return ("neck", 0.055 * scale)
    if name == "head":
        return ("head", 0.085 * scale)
    if name in ("jaw", "tongue_1", "tongue_2"):
        return ("face_detail", 0.028 * scale)
    if name.startswith(("eye_", "upper_eyelid_", "lower_eyelid_")):
        return ("face_detail", 0.018 * scale)
    if name.startswith("clavicle_"):
        return ("shoulder", 0.068 * scale)
    if name.startswith("upper_arm_"):
        return ("arm", 0.058 * scale)
    if name.startswith("forearm_"):
        return ("arm_distal", 0.048 * scale)
    if name.startswith("hand_"):
        return ("hand", 0.032 * scale)
    if any(name.startswith(f"{f}_") for f in ("thumb", "index", "middle", "ring", "pinky")):
        return ("finger", 0.015 * scale)
    if name.startswith("thigh_"):
        return ("leg", 0.075 * scale)
    if name.startswith("shin_"):
        return ("leg", 0.056 * scale)
    if name.startswith(("foot_", "toe_")):
        return ("foot", 0.036 * scale)
    return ("torso", 0.060 * scale)


def compute_geodesic_skin_weights(
    vertices: list[Vec],
    skeleton: Skeleton,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[float, float, float, float]]]:
    """Compute smooth anatomical geodesic/heat skin weights (top-4 influences, normalized)."""
    bones = skeleton.bones
    num_bones = len(bones)
    if num_bones == 0:
        raise ValueError("Skeleton must contain at least one bone")

    # Infer anatomical bounds from skeleton for cross-limb barriers
    max_z = max(max(b.head[2], b.tail[2]) for b in bones)
    min_z = min(min(b.head[2], b.tail[2]) for b in bones)
    skel_h = max(max_z - min_z, 0.2)
    scale = skel_h / 1.74

    ji = skeleton.joint_index
    z_neck = bones[ji["neck_1"]].head[2] if "neck_1" in ji else (min_z + 0.835 * skel_h)
    z_chin = bones[ji["head"]].head[2] if "head" in ji else (min_z + 0.875 * skel_h)
    z_pelvis = bones[ji["pelvis"]].head[2] if "pelvis" in ji else (min_z + 0.525 * skel_h)

    if "upper_arm_l" in ji:
        shoulder_x = abs(bones[ji["upper_arm_l"]].head[0])
    else:
        shoulder_x = 0.115 * skel_h

    if "thigh_l" in ji:
        hip_x = abs(bones[ji["thigh_l"]].head[0])
    else:
        hip_x = 0.056 * skel_h

    # Precompute compact per-bone tuples for fast inner loop
    # (idx, hx, hy, hz, abx, aby, abz, inv_ab2, inv_sigma2, side, region_code)
    # region_code:
    # 0=root, 1=torso, 2=neck, 3=head, 4=face_detail, 5=shoulder,
    # 6=arm, 7=arm_distal, 8=hand, 9=finger, 10=leg, 11=foot
    region_map = {
        "root": 0,
        "torso": 1,
        "neck": 2,
        "head": 3,
        "face_detail": 4,
        "shoulder": 5,
        "arm": 6,
        "arm_distal": 7,
        "hand": 8,
        "finger": 9,
        "leg": 10,
        "foot": 11,
    }
    bone_table: list[tuple[int, float, float, float, float, float, float, float, float, int, int]] = []
    for idx, b in enumerate(bones):
        hx, hy, hz = b.head
        tx, ty, tz = b.tail
        abx, aby, abz = tx - hx, ty - hy, tz - hz
        ab2 = abx * abx + aby * aby + abz * abz
        inv_ab2 = (1.0 / ab2) if ab2 > 1e-12 else 0.0
        region_str, sigma = _bone_region_and_sigma(b.name, scale)
        inv_sigma2 = 1.0 / (sigma * sigma)
        side = _bone_side(b.name)
        bone_table.append(
            (idx, hx, hy, hz, abx, aby, abz, inv_ab2, inv_sigma2, side, region_map[region_str])
        )

    torso_arm_boundary = shoulder_x * 0.92
    torso_distal_boundary = max(hip_x * 1.95, shoulder_x * 0.85)
    head_barrier_z = z_neck + 0.015 * scale
    leg_barrier_z = z_pelvis + 0.05 * scale
    side_eps = 0.005 * scale

    joints_out: list[tuple[int, int, int, int]] = []
    weights_out: list[tuple[float, float, float, float]] = []
    _exp = math.exp
    _sqrt = math.sqrt

    for vx, vy, vz in vertices:
        abs_x = abs(vx)
        is_head_zone = vz > z_chin - 0.015 * scale
        is_below_neck = vz < head_barrier_z
        is_torso_core = abs_x < torso_arm_boundary and vz < head_barrier_z
        is_outer_arm = abs_x > shoulder_x * 1.12 and vz > z_pelvis - 0.25 * scale and vz < z_chin

        # Track top 4 (weight, bone_idx) and fallback closest bone
        w0 = w1 = w2 = w3 = 0.0
        i0 = i1 = i2 = i3 = 0
        best_d_eff = 1e30
        best_idx = 0

        for (
            idx,
            hx,
            hy,
            hz,
            abx,
            aby,
            abz,
            inv_ab2,
            inv_sigma2,
            side,
            rc,
        ) in bone_table:
            if rc == 0:
                # Root is ground transform anchor; never bind directly unless skeleton has only root
                if num_bones > 1:
                    continue

            # Point-to-segment distance
            px = vx - hx
            py = vy - hy
            pz = vz - hz
            if inv_ab2 > 0.0:
                t = (px * abx + py * aby + pz * abz) * inv_ab2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dx = px - abx * t
                dy = py - aby * t
                dz = pz - abz * t
            else:
                dx, dy, dz = px, py, pz
            d = _sqrt(dx * dx + dy * dy + dz * dz)

            # Anatomical geodesic barriers (prevent cross-limb & cross-side bleed)
            penalty = 0.0
            if side == 1 and vx < -side_eps:
                penalty += 0.35 * scale + 2.5 * abs_x
            elif side == -1 and vx > side_eps:
                penalty += 0.35 * scale + 2.5 * abs_x

            # Head vs body barrier
            if (rc == 3 or rc == 4) and is_below_neck:
                penalty += 0.40 * scale + 1.5 * (head_barrier_z - vz)
            elif is_head_zone and rc not in (2, 3, 4):
                penalty += 0.35 * scale

            # Face details stay tightly local to their exact feature
            if rc == 4 and d > 0.045 * scale:
                penalty += 0.12 * scale

            # Arm vs torso / hip / leg barrier
            if rc in (7, 8, 9) and abs_x < torso_distal_boundary:
                penalty += 0.35 * scale + 1.8 * (torso_distal_boundary - abs_x)
            elif rc == 6 and is_torso_core and vz < z_neck - 0.07 * scale:
                penalty += 0.25 * scale + 1.5 * (torso_arm_boundary - abs_x)
            elif rc in (1, 10, 11) and is_outer_arm:
                penalty += 0.35 * scale + 1.8 * (abs_x - shoulder_x * 1.12)

            # Leg bones shouldn't pull upper torso
            if rc in (10, 11) and vz > leg_barrier_z:
                penalty += 0.30 * scale + 1.5 * (vz - leg_barrier_z)

            d_eff = d + penalty
            if d_eff < best_d_eff:
                best_d_eff = d_eff
                best_idx = idx

            arg = d_eff * d_eff * inv_sigma2
            if arg > 32.0:
                continue
            w = _exp(-arg)

            if w > w3:
                if w > w0:
                    w3, i3 = w2, i2
                    w2, i2 = w1, i1
                    w1, i1 = w0, i0
                    w0, i0 = w, idx
                elif w > w1:
                    w3, i3 = w2, i2
                    w2, i2 = w1, i1
                    w1, i1 = w, idx
                elif w > w2:
                    w3, i3 = w2, i2
                    w2, i2 = w, idx
                else:
                    w3, i3 = w, idx

        total = w0 + w1 + w2 + w3
        if total <= 1e-12:
            joints_out.append((best_idx, 0, 0, 0))
            weights_out.append((1.0, 0.0, 0.0, 0.0))
        else:
            inv_t = 1.0 / total
            nw0 = w0 * inv_t
            nw1 = w1 * inv_t
            nw2 = w2 * inv_t
            nw3 = w3 * inv_t

            # Prune negligible tails and pad unused slots with (0, 0.0)
            if nw3 < 1e-7:
                nw3, i3 = 0.0, 0
            if nw2 < 1e-7:
                nw2, i2 = 0.0, 0
            if nw1 < 1e-7:
                nw1, i1 = 0.0, 0

            # Renormalize strictly so sum(w) == 1.0 within floating-point precision
            s = nw0 + nw1 + nw2 + nw3
            inv_s = 1.0 / s
            nw1 *= inv_s
            nw2 *= inv_s
            nw3 *= inv_s
            nw0 = max(0.0, 1.0 - (nw1 + nw2 + nw3))
            joints_out.append((i0, i1, i2, i3))
            weights_out.append((nw0, nw1, nw2, nw3))

    return joints_out, weights_out


def skin_mesh_part(part: Any, skeleton: Skeleton) -> Any:
    """Return a copy of a MeshPart (duck-typed) with .joints and .weights populated."""
    if isinstance(part, dict):
        mesh = part["mesh"]
        joints, weights = compute_geodesic_skin_weights(mesh.vertices, skeleton)
        out = dict(part)
        out["joints"] = joints
        out["weights"] = weights
        return out

    joints, weights = compute_geodesic_skin_weights(part.mesh.vertices, skeleton)
    skinned = copy.copy(part)
    skinned.joints = joints
    skinned.weights = weights
    return skinned


def validate_skin_weights(
    joints: list[tuple[int, int, int, int]],
    weights: list[tuple[float, float, float, float]],
    num_bones: int,
) -> tuple[bool, list[str]]:
    """Validate joint indices, weight non-negativity, and sum-to-one normalization."""
    errors: list[str] = []
    if num_bones <= 0:
        errors.append(f"num_bones must be positive, got {num_bones}")
        return False, errors

    if len(joints) != len(weights):
        errors.append(f"length mismatch: len(joints)={len(joints)} != len(weights)={len(weights)}")
        return False, errors

    max_errors = 25
    for idx, (jt, wt) in enumerate(zip(joints, weights)):
        if len(jt) != 4 or len(wt) != 4:
            errors.append(f"vertex {idx}: expected 4-tuples, got lens ({len(jt)}, {len(wt)})")
        else:
            for slot, j in enumerate(jt):
                if isinstance(j, bool) or not isinstance(j, int) or j < 0 or j >= num_bones:
                    errors.append(f"vertex {idx} slot {slot}: invalid joint index {j!r} (num_bones={num_bones})")
            w_sum = 0.0
            for slot, w in enumerate(wt):
                if not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0.0:
                    errors.append(f"vertex {idx} slot {slot}: invalid weight {w!r}")
                else:
                    w_sum += float(w)
            if abs(w_sum - 1.0) >= 1e-4:
                errors.append(f"vertex {idx}: weights sum to {w_sum:.6f}, expected 1.0")
        if len(errors) >= max_errors:
            errors.append("... additional skin-weight validation errors truncated")
            break

    return (len(errors) == 0, errors)


# ---------------------------------------------------------------------------
# 52 ARKit / FACS 3D Facial Blendshapes & Expression Presets
# ---------------------------------------------------------------------------

FACS_52_NAMES: tuple[str, ...] = (
    # Eyes (14)
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    # Jaw (4)
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    # Mouth (23)
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    # Brows (5)
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    # Cheeks (3)
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    # Nose (2)
    "noseSneerLeft",
    "noseSneerRight",
    # Tongue (1)
    "tongueOut",
)

assert len(FACS_52_NAMES) == 52

EXPRESSION_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {},
    "warm_smile": {
        "mouthSmileLeft": 0.65,
        "mouthSmileRight": 0.65,
        "cheekSquintLeft": 0.35,
        "cheekSquintRight": 0.35,
        "eyeSquintLeft": 0.20,
        "eyeSquintRight": 0.20,
        "browInnerUp": 0.10,
        "jawOpen": 0.05,
    },
    "laughing": {
        "mouthSmileLeft": 0.90,
        "mouthSmileRight": 0.90,
        "jawOpen": 0.55,
        "cheekSquintLeft": 0.70,
        "cheekSquintRight": 0.70,
        "eyeSquintLeft": 0.55,
        "eyeSquintRight": 0.55,
        "mouthUpperUpLeft": 0.30,
        "mouthUpperUpRight": 0.30,
        "browOuterUpLeft": 0.20,
        "browOuterUpRight": 0.20,
    },
    "focused": {
        "browDownLeft": 0.45,
        "browDownRight": 0.45,
        "eyeSquintLeft": 0.35,
        "eyeSquintRight": 0.35,
        "mouthPressLeft": 0.30,
        "mouthPressRight": 0.30,
        "jawForward": 0.10,
    },
    "surprised": {
        "browInnerUp": 0.85,
        "browOuterUpLeft": 0.80,
        "browOuterUpRight": 0.80,
        "eyeWideLeft": 0.85,
        "eyeWideRight": 0.85,
        "jawOpen": 0.65,
        "mouthFunnel": 0.40,
    },
    "skeptical": {
        "browOuterUpLeft": 0.75,
        "browDownRight": 0.55,
        "eyeSquintRight": 0.35,
        "mouthSmileLeft": 0.20,
        "mouthLeft": 0.25,
        "mouthPressLeft": 0.20,
        "mouthPressRight": 0.20,
    },
    "determined": {
        "browDownLeft": 0.55,
        "browDownRight": 0.55,
        "eyeSquintLeft": 0.30,
        "eyeSquintRight": 0.30,
        "mouthPressLeft": 0.45,
        "mouthPressRight": 0.45,
        "mouthShrugLower": 0.30,
        "jawForward": 0.20,
    },
    "sad": {
        "browInnerUp": 0.75,
        "mouthFrownLeft": 0.65,
        "mouthFrownRight": 0.65,
        "mouthShrugLower": 0.35,
        "eyeLookDownLeft": 0.25,
        "eyeLookDownRight": 0.25,
        "eyeBlinkLeft": 0.15,
        "eyeBlinkRight": 0.15,
    },
    "angry": {
        "browDownLeft": 0.90,
        "browDownRight": 0.90,
        "noseSneerLeft": 0.60,
        "noseSneerRight": 0.60,
        "eyeSquintLeft": 0.45,
        "eyeSquintRight": 0.45,
        "mouthFrownLeft": 0.50,
        "mouthFrownRight": 0.50,
        "mouthUpperUpLeft": 0.35,
        "mouthUpperUpRight": 0.35,
        "jawForward": 0.25,
    },
    "tired": {
        "eyeBlinkLeft": 0.45,
        "eyeBlinkRight": 0.45,
        "browInnerUp": 0.25,
        "mouthFrownLeft": 0.20,
        "mouthFrownRight": 0.20,
        "jawOpen": 0.15,
        "eyeLookDownLeft": 0.30,
        "eyeLookDownRight": 0.30,
    },
}

EXPRESSION_LABELS: dict[str, str] = {
    "neutral": "Neutral",
    "warm_smile": "Warm Smile",
    "laughing": "Laughing",
    "focused": "Focused",
    "surprised": "Surprised",
    "skeptical": "Skeptical",
    "determined": "Determined",
    "sad": "Sad",
    "angry": "Angry",
    "tired": "Tired",
}

EXPRESSION_DESCRIPTIONS: dict[str, str] = {
    "neutral": "Relaxed baseline facial posture with zero active blendshapes.",
    "warm_smile": "Genuine Duchenne smile with soft cheek lift and gentle eye crinkles.",
    "laughing": "Open-mouth joyful laugh with high cheek squint and lifted outer brows.",
    "focused": "Concentrated gaze with lowered brows, mild squint, and pressed lips.",
    "surprised": "Wide-eyed astonishment with raised inner/outer brows and dropped jaw.",
    "skeptical": "Asymmetric raised left brow, squinted right eye, and subtle smirk.",
    "determined": "Set jaw, knit brows, and firm pressed mouth conveying resolve.",
    "sad": "Lifted inner brows, downturned mouth corners, and downcast eyes.",
    "angry": "Deeply furrowed brows, nasal sneer, squinted eyes, and tense jaw.",
    "tired": "Heavy half-closed eyelids, slight mouth droop, and downward gaze.",
}


def build_facs_52_blendshapes(
    vertices: list[Vec],
    landmarks_z: dict[str, float],
    anchors: dict[str, Any],
) -> dict[str, list[Vec]]:
    """Build all 52 ARKit/FACS 3D facial displacement morph targets (Z-up, -Y front, +X left).

    Optimized via head-Z bounding filter so full-body meshes run in <0.15s.
    Guarantees every one of the 52 targets has realistic non-zero anatomical displacement
    localized to the head region.
    """
    n_verts = len(vertices)
    zero: Vec = (0.0, 0.0, 0.0)
    if n_verts == 0:
        return {name: [] for name in FACS_52_NAMES}

    # Resolve head vertical landmarks from landmarks_z or vertex Z extent
    max_z = max(v[2] for v in vertices)
    min_z = min(v[2] for v in vertices)
    span_z = max(max_z - min_z, 0.18)

    # Infer whether vertices are a full body or an isolated head mesh
    if landmarks_z and any(k in landmarks_z for k in ("chin", "mouth", "eye", "eyes", "crown")):
        est_h = max(max_z, 0.2)
        z_crown = _landmark_z(landmarks_z, ("crown", "top", "head_top"), max_z)
        z_chin = _landmark_z(landmarks_z, ("chin", "jaw"), z_crown - 0.125 * est_h)
        head_h = max(z_crown - z_chin, 0.14)
        z_mouth = _landmark_z(landmarks_z, ("mouth", "lips"), z_chin + 0.20 * head_h)
        z_nose = _landmark_z(landmarks_z, ("nose", "nose_tip"), z_chin + 0.38 * head_h)
        z_eye = _landmark_z(landmarks_z, ("eye", "eyes"), z_chin + 0.54 * head_h)
        z_brow = _landmark_z(landmarks_z, ("brow", "brows"), z_chin + 0.64 * head_h)
    else:
        z_crown = max_z
        if span_z > 0.6:
            # Full-body heuristic
            head_h = 0.125 * max_z
            z_chin = z_crown - head_h
        else:
            # Isolated head mesh heuristic
            head_h = span_z
            z_chin = min_z
        z_mouth = z_chin + 0.20 * head_h
        z_nose = z_chin + 0.38 * head_h
        z_eye = z_chin + 0.54 * head_h
        z_brow = z_chin + 0.64 * head_h

    head_scale = max(head_h / 0.218, 0.35)
    z_filter_min = z_chin - 0.06 * head_scale

    # Head-Z bounding filter for fast evaluation
    head_indices = [i for i, v in enumerate(vertices) if v[2] >= z_filter_min]
    if not head_indices:
        head_indices = list(range(n_verts))

    # Detect actual head facial surface Y & lateral extent from head vertices
    head_ys = [vertices[i][1] for i in head_indices]
    head_xs = [vertices[i][0] for i in head_indices]
    y_front = min(head_ys)
    y_back = max(head_ys)
    y_center = 0.5 * (y_front + y_back)
    head_half_w = max(max(abs(x) for x in head_xs), 0.055 * head_scale)
    face_y = y_front + 0.08 * (y_back - y_front)

    # Pull anatomical anchors (respecting caller anchors when provided)
    eye_x = min(0.032 * head_scale, head_half_w * 0.45)
    eye_l_pos = _anchor_vec(anchors, ("eye_l", "left_eye"), (eye_x, face_y, z_eye))
    eye_r_pos = _anchor_vec(anchors, ("eye_r", "right_eye"), (-eye_x, face_y, z_eye))
    mouth_pos = _anchor_vec(anchors, ("mouth", "lips"), (0.0, y_front + 0.04 * (y_back - y_front), z_mouth))
    chin_pos = _anchor_vec(anchors, ("chin", "jaw_tip"), (0.0, mouth_pos[1] + 0.005 * head_scale, z_chin))
    nose_pos = _anchor_vec(anchors, ("nose", "nose_tip"), (0.0, y_front, z_nose))

    ey = 0.5 * (eye_l_pos[1] + eye_r_pos[1])
    ex = max(0.5 * (abs(eye_l_pos[0]) + abs(eye_r_pos[0])), 0.018 * head_scale)
    my = mouth_pos[1]
    mouth_hw = min(0.026 * head_scale, head_half_w * 0.42)
    cheek_x = min(0.050 * head_scale, head_half_w * 0.72)
    cheek_y = ey + 0.012 * head_scale
    cheek_z = 0.5 * (z_nose + z_mouth) + 0.006 * head_scale
    brow_y = ey
    brow_inner_x = ex * 0.48
    brow_outer_x = min(ex * 1.45, head_half_w * 0.68)
    nose_wing_x = min(0.016 * head_scale, head_half_w * 0.28)
    nose_y = nose_pos[1] + 0.006 * head_scale

    # Pre-unpack head vertex coordinates for tight inner loops
    h_coords = [(idx, vertices[idx][0], vertices[idx][1], vertices[idx][2]) for idx in head_indices]
    s = head_scale
    _exp = math.exp

    # Each zone spec: (center, radii=(rx, ry, rz), base_disp=(dx, dy, dz), mode)
    # mode controls subtle anatomical shaping beyond uniform Gaussian displacement:
    # "uniform": w * base_disp
    # "eyelid_blink": upper half moves down, lower half moves slightly up
    # "eyelid_wide": upper half moves up, lower half moves slightly down
    # "jaw_open": hinged drop downward + posterior arc around TMJ
    # "mouth_close": upper lip down, lower lip up toward z_mouth
    # "mouth_funnel": forward + slight radial opening
    # "mouth_pucker": forward + strong horizontal/vertical purse toward center
    # "mouth_press": pinch vertically toward z_mouth + slight inward
    # "cheek_puff": bilateral outward inflation away from x=0 and forward -Y
    # "brow_inner": bilateral lift at glabella + slight medial pull
    zone_specs: dict[str, tuple[Vec, Vec, Vec, str]] = {
        # Eyes (14)
        "eyeBlinkLeft": ((ex, ey, z_eye), (0.020 * s, 0.028 * s, 0.016 * s), (0.0, 0.0015 * s, -0.0085 * s), "eyelid_blink"),
        "eyeBlinkRight": ((-ex, ey, z_eye), (0.020 * s, 0.028 * s, 0.016 * s), (0.0, 0.0015 * s, -0.0085 * s), "eyelid_blink"),
        "eyeLookDownLeft": ((ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.015 * s), (0.0, 0.001 * s, -0.0045 * s), "uniform"),
        "eyeLookDownRight": ((-ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.015 * s), (0.0, 0.001 * s, -0.0045 * s), "uniform"),
        "eyeLookInLeft": ((ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.014 * s), (-0.0045 * s, 0.0, 0.0), "uniform"),
        "eyeLookInRight": ((-ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.014 * s), (0.0045 * s, 0.0, 0.0), "uniform"),
        "eyeLookOutLeft": ((ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.014 * s), (0.0045 * s, 0.0, 0.0), "uniform"),
        "eyeLookOutRight": ((-ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.014 * s), (-0.0045 * s, 0.0, 0.0), "uniform"),
        "eyeLookUpLeft": ((ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.015 * s), (0.0, -0.001 * s, 0.0045 * s), "uniform"),
        "eyeLookUpRight": ((-ex, ey, z_eye), (0.018 * s, 0.026 * s, 0.015 * s), (0.0, -0.001 * s, 0.0045 * s), "uniform"),
        "eyeSquintLeft": ((ex, ey, z_eye - 0.008 * s), (0.024 * s, 0.030 * s, 0.016 * s), (-0.0015 * s, -0.0015 * s, 0.0055 * s), "uniform"),
        "eyeSquintRight": ((-ex, ey, z_eye - 0.008 * s), (0.024 * s, 0.030 * s, 0.016 * s), (0.0015 * s, -0.0015 * s, 0.0055 * s), "uniform"),
        "eyeWideLeft": ((ex, ey, z_eye), (0.020 * s, 0.028 * s, 0.017 * s), (0.0, -0.001 * s, 0.0065 * s), "eyelid_wide"),
        "eyeWideRight": ((-ex, ey, z_eye), (0.020 * s, 0.028 * s, 0.017 * s), (0.0, -0.001 * s, 0.0065 * s), "eyelid_wide"),
        # Jaw (4)
        "jawForward": ((0.0, chin_pos[1], 0.5 * (z_chin + z_mouth)), (0.052 * s, 0.052 * s, 0.034 * s), (0.0, -0.0085 * s, 0.0), "uniform"),
        "jawLeft": ((0.0, chin_pos[1], 0.5 * (z_chin + z_mouth)), (0.052 * s, 0.052 * s, 0.034 * s), (0.0075 * s, 0.0, 0.0), "uniform"),
        "jawRight": ((0.0, chin_pos[1], 0.5 * (z_chin + z_mouth)), (0.052 * s, 0.052 * s, 0.034 * s), (-0.0075 * s, 0.0, 0.0), "uniform"),
        "jawOpen": ((0.0, chin_pos[1], z_chin + 0.010 * s), (0.058 * s, 0.058 * s, 0.038 * s), (0.0, 0.005 * s, -0.016 * s), "jaw_open"),
        # Mouth (23)
        "mouthClose": ((0.0, my, z_mouth), (0.034 * s, 0.032 * s, 0.018 * s), (0.0, 0.001 * s, 0.005 * s), "mouth_close"),
        "mouthFunnel": ((0.0, my, z_mouth), (0.032 * s, 0.032 * s, 0.022 * s), (0.0, -0.010 * s, 0.004 * s), "mouth_funnel"),
        "mouthPucker": ((0.0, my, z_mouth), (0.032 * s, 0.032 * s, 0.022 * s), (0.0, -0.011 * s, 0.0), "mouth_pucker"),
        "mouthLeft": ((0.0, my, z_mouth), (0.036 * s, 0.034 * s, 0.022 * s), (0.008 * s, 0.0, 0.0), "uniform"),
        "mouthRight": ((0.0, my, z_mouth), (0.036 * s, 0.034 * s, 0.022 * s), (-0.008 * s, 0.0, 0.0), "uniform"),
        "mouthSmileLeft": ((mouth_hw, my, z_mouth), (0.026 * s, 0.034 * s, 0.022 * s), (0.008 * s, 0.006 * s, 0.009 * s), "uniform"),
        "mouthSmileRight": ((-mouth_hw, my, z_mouth), (0.026 * s, 0.034 * s, 0.022 * s), (-0.008 * s, 0.006 * s, 0.009 * s), "uniform"),
        "mouthFrownLeft": ((mouth_hw, my, z_mouth), (0.024 * s, 0.032 * s, 0.020 * s), (0.0015 * s, 0.003 * s, -0.008 * s), "uniform"),
        "mouthFrownRight": ((-mouth_hw, my, z_mouth), (0.024 * s, 0.032 * s, 0.020 * s), (-0.0015 * s, 0.003 * s, -0.008 * s), "uniform"),
        "mouthDimpleLeft": ((mouth_hw * 1.15, my + 0.006 * s, z_mouth), (0.022 * s, 0.030 * s, 0.018 * s), (0.005 * s, 0.006 * s, 0.001 * s), "uniform"),
        "mouthDimpleRight": ((-mouth_hw * 1.15, my + 0.006 * s, z_mouth), (0.022 * s, 0.030 * s, 0.018 * s), (-0.005 * s, 0.006 * s, 0.001 * s), "uniform"),
        "mouthStretchLeft": ((mouth_hw, my, z_mouth - 0.003 * s), (0.024 * s, 0.030 * s, 0.018 * s), (0.009 * s, 0.002 * s, -0.003 * s), "uniform"),
        "mouthStretchRight": ((-mouth_hw, my, z_mouth - 0.003 * s), (0.024 * s, 0.030 * s, 0.018 * s), (-0.009 * s, 0.002 * s, -0.003 * s), "uniform"),
        "mouthRollLower": ((0.0, my, z_mouth - 0.009 * s), (0.030 * s, 0.030 * s, 0.014 * s), (0.0, 0.006 * s, 0.004 * s), "uniform"),
        "mouthRollUpper": ((0.0, my, z_mouth + 0.009 * s), (0.030 * s, 0.030 * s, 0.014 * s), (0.0, 0.006 * s, -0.004 * s), "uniform"),
        "mouthShrugLower": ((0.0, my, z_mouth - 0.012 * s), (0.030 * s, 0.032 * s, 0.018 * s), (0.0, -0.004 * s, 0.0065 * s), "uniform"),
        "mouthShrugUpper": ((0.0, my, z_mouth + 0.010 * s), (0.030 * s, 0.032 * s, 0.016 * s), (0.0, -0.004 * s, 0.0055 * s), "uniform"),
        "mouthPressLeft": ((mouth_hw * 0.55, my, z_mouth), (0.022 * s, 0.028 * s, 0.016 * s), (0.0, 0.003 * s, 0.0045 * s), "mouth_press"),
        "mouthPressRight": ((-mouth_hw * 0.55, my, z_mouth), (0.022 * s, 0.028 * s, 0.016 * s), (0.0, 0.003 * s, 0.0045 * s), "mouth_press"),
        "mouthLowerDownLeft": ((mouth_hw * 0.65, my, z_mouth - 0.010 * s), (0.022 * s, 0.028 * s, 0.016 * s), (0.001 * s, -0.003 * s, -0.008 * s), "uniform"),
        "mouthLowerDownRight": ((-mouth_hw * 0.65, my, z_mouth - 0.010 * s), (0.022 * s, 0.028 * s, 0.016 * s), (-0.001 * s, -0.003 * s, -0.008 * s), "uniform"),
        "mouthUpperUpLeft": ((mouth_hw * 0.65, my, z_mouth + 0.010 * s), (0.022 * s, 0.028 * s, 0.016 * s), (0.001 * s, -0.003 * s, 0.0075 * s), "uniform"),
        "mouthUpperUpRight": ((-mouth_hw * 0.65, my, z_mouth + 0.010 * s), (0.022 * s, 0.028 * s, 0.016 * s), (-0.001 * s, -0.003 * s, 0.0075 * s), "uniform"),
        # Brows (5)
        "browDownLeft": ((ex, brow_y, z_brow), (0.028 * s, 0.032 * s, 0.018 * s), (-0.003 * s, -0.002 * s, -0.0075 * s), "uniform"),
        "browDownRight": ((-ex, brow_y, z_brow), (0.028 * s, 0.032 * s, 0.018 * s), (0.003 * s, -0.002 * s, -0.0075 * s), "uniform"),
        "browInnerUp": ((0.0, brow_y, z_brow), (0.026 * s, 0.032 * s, 0.018 * s), (0.0, -0.0015 * s, 0.0075 * s), "brow_inner"),
        "browOuterUpLeft": ((brow_outer_x, brow_y + 0.006 * s, z_brow), (0.024 * s, 0.032 * s, 0.018 * s), (0.0015 * s, 0.0, 0.008 * s), "uniform"),
        "browOuterUpRight": ((-brow_outer_x, brow_y + 0.006 * s, z_brow), (0.024 * s, 0.032 * s, 0.018 * s), (-0.0015 * s, 0.0, 0.008 * s), "uniform"),
        # Cheeks (3)
        "cheekPuff": ((0.0, cheek_y, cheek_z), (0.068 * s, 0.044 * s, 0.032 * s), (0.009 * s, -0.008 * s, 0.0), "cheek_puff"),
        "cheekSquintLeft": ((cheek_x, cheek_y, cheek_z + 0.008 * s), (0.030 * s, 0.036 * s, 0.024 * s), (0.002 * s, -0.004 * s, 0.007 * s), "uniform"),
        "cheekSquintRight": ((-cheek_x, cheek_y, cheek_z + 0.008 * s), (0.030 * s, 0.036 * s, 0.024 * s), (-0.002 * s, -0.004 * s, 0.007 * s), "uniform"),
        # Nose (2)
        "noseSneerLeft": ((nose_wing_x, nose_y, z_nose), (0.018 * s, 0.028 * s, 0.018 * s), (0.002 * s, -0.002 * s, 0.0065 * s), "uniform"),
        "noseSneerRight": ((-nose_wing_x, nose_y, z_nose), (0.018 * s, 0.028 * s, 0.018 * s), (-0.002 * s, -0.002 * s, 0.0065 * s), "uniform"),
        # Tongue (1)
        "tongueOut": ((0.0, my, z_mouth - 0.004 * s), (0.022 * s, 0.030 * s, 0.016 * s), (0.0, -0.014 * s, -0.003 * s), "uniform"),
    }

    min_peak_sq = (0.0018 * s) ** 2
    max_disp = 0.022 * s
    max_disp_sq = max_disp * max_disp
    blendshapes: dict[str, list[Vec]] = {}

    for name in FACS_52_NAMES:
        (cx, cy, cz), (rx, ry, rz), (bx, by, bz), mode = zone_specs[name]
        inv_rx = 1.0 / max(rx, 1e-4)
        inv_ry = 1.0 / max(ry, 1e-4)
        inv_rz = 1.0 / max(rz, 1e-4)

        deltas = [zero] * n_verts
        peak_sq = 0.0

        # Front-face soft guard so rear of skull isn't accidentally pulled
        y_cut = y_center + 0.035 * s

        for idx, vx, vy, vz in h_coords:
            if vy > y_cut:
                continue
            dx_c = (vx - cx) * inv_rx
            if dx_c > 2.6 or dx_c < -2.6:
                continue
            dz_c = (vz - cz) * inv_rz
            if dz_c > 2.6 or dz_c < -2.6:
                continue
            dy_c = (vy - cy) * inv_ry
            if dy_c > 2.6 or dy_c < -2.6:
                continue

            if mode == "cheek_puff":
                # Bilateral Gaussian peaks at +/- cheek_x
                lx = (abs(vx) - cheek_x) / (0.028 * s)
                dist2 = lx * lx + dy_c * dy_c + dz_c * dz_c
            else:
                dist2 = dx_c * dx_c + dy_c * dy_c + dz_c * dz_c

            if dist2 > 6.76:  # 2.6^2
                continue
            w = _exp(-dist2)
            if w < 1e-4:
                continue

            if mode == "uniform":
                ox, oy, oz = bx * w, by * w, bz * w
            elif mode == "eyelid_blink":
                if vz >= cz:
                    ox, oy, oz = bx * w, by * w, bz * w
                else:
                    ox, oy, oz = bx * w, by * w, -0.25 * bz * w
            elif mode == "eyelid_wide":
                if vz >= cz:
                    ox, oy, oz = bx * w, by * w, bz * w
                else:
                    ox, oy, oz = bx * w, by * w, -0.30 * bz * w
            elif mode == "jaw_open":
                # Strongest at and below mouth; upper lip remains stable
                if vz > z_mouth + 0.008 * s:
                    continue
                drop_fac = 1.0 if vz <= z_mouth else max(0.0, 1.0 - (vz - z_mouth) / (0.008 * s))
                wf = w * drop_fac
                ox, oy, oz = 0.0, by * wf, bz * wf
            elif mode == "mouth_close":
                sgn_z = 1.0 if vz < cz else -0.8
                ox, oy, oz = 0.0, by * w, bz * sgn_z * w
            elif mode == "mouth_funnel":
                ox = -(vx - cx) * 0.22 * w
                oy = by * w
                oz = (0.004 * s if vz >= cz else -0.004 * s) * w
            elif mode == "mouth_pucker":
                ox = -(vx - cx) * 0.34 * w
                oy = by * w
                oz = -(vz - cz) * 0.18 * w
            elif mode == "mouth_press":
                sgn_z = 1.0 if vz < cz else -1.0
                ox = 0.0
                oy = by * w
                oz = bz * sgn_z * w
            elif mode == "cheek_puff":
                sgn_x = 1.0 if vx >= 0.0 else -1.0
                ox = sgn_x * bx * w
                oy = by * w
                oz = 0.0
            elif mode == "brow_inner":
                med = -0.0015 * s if vx > 0.0 else (0.0015 * s if vx < 0.0 else 0.0)
                ox = med * w
                oy = by * w
                oz = bz * w
            else:
                ox, oy, oz = bx * w, by * w, bz * w

            mag2 = ox * ox + oy * oy + oz * oz
            if mag2 > max_disp_sq:
                clamp_s = max_disp / math.sqrt(mag2)
                ox *= clamp_s
                oy *= clamp_s
                oz *= clamp_s
                mag2 = max_disp_sq
            if mag2 > peak_sq:
                peak_sq = mag2
            deltas[idx] = (ox, oy, oz)

        # Fallback for coarse/sparse head meshes so no FACS target is ever all-zero
        if peak_sq < min_peak_sq:
            target_pt = (cheek_x if mode == "cheek_puff" else cx, cy, cz)
            # Choose characteristic non-zero displacement vector
            fx, fy, fz = bx, by, bz
            f_len = math.sqrt(fx * fx + fy * fy + fz * fz)
            if f_len < 0.003 * s:
                fx, fy, fz = (0.0, -0.005 * s, 0.003 * s)
            # Find K nearest vertices in head region
            k_count = min(12, len(h_coords))
            dists = [
                ((vx - target_pt[0]) ** 2 + (vy - target_pt[1]) ** 2 + (vz - target_pt[2]) ** 2, idx)
                for idx, vx, vy, vz in h_coords
            ]
            dists.sort(key=lambda item: item[0])
            nearest = dists[:k_count]
            sigma2 = max(nearest[-1][0], (0.015 * s) ** 2)
            for d2, idx in nearest:
                w = _exp(-d2 / sigma2)
                deltas[idx] = (fx * w, fy * w, fz * w)

        blendshapes[name] = deltas

    return blendshapes


# ---------------------------------------------------------------------------
# Forward Kinematics, PSD, Gaze IK, Grounding & Dual-Quaternion Posing
# ---------------------------------------------------------------------------

# Joints that receive Pose Space Deformation (PSD) volume-preserving corrective bulge
_PSD_JOINTS: dict[str, tuple[float, float]] = {
    # bone_name: (radius_factor, max_bulge_m_at_174)
    "forearm_l": (0.105, 0.008),
    "forearm_r": (0.105, 0.008),
    "shin_l": (0.115, 0.009),
    "shin_r": (0.115, 0.009),
    "upper_arm_l": (0.125, 0.008),
    "upper_arm_r": (0.125, 0.008),
}


def _quat_angle_deg(q: Quat) -> float:
    w = min(1.0, max(-1.0, abs(q[0])))
    return math.degrees(2.0 * math.acos(w))


def _eye_gaze_local_quat(
    eye_world_pos: Vec,
    head_world_q: Quat,
    gaze_target: Vec,
) -> Quat:
    """Compute clamped local eye rotation toward gaze_target from bind forward (0, -1, 0)."""
    dir_world = _v_norm(_v_sub(gaze_target, eye_world_pos), (0.0, -1.0, 0.0))
    dir_local = quat_rotate(quat_conj(head_world_q), dir_world)
    lx, ly, lz = dir_local
    forward = -ly
    if forward < 1e-4:
        forward = 1e-4
    yaw_deg = math.degrees(math.atan2(lx, forward))
    pitch_deg = math.degrees(math.atan2(lz, math.hypot(lx, forward)))
    yaw_deg = max(-35.0, min(35.0, yaw_deg))
    pitch_deg = max(-25.0, min(25.0, pitch_deg))
    # Rotate (0, -1, 0): -pitch around X lifts to +Z; +yaw around Z turns to +X
    return quat_from_euler_deg(-pitch_deg, 0.0, yaw_deg)


def compute_pose_transforms(
    skeleton: Skeleton,
    pose: PoseSpec,
) -> tuple[list[Quat], list[Vec], list[DualQuat], dict[str, float]]:
    """Run forward kinematics over the 65-bone hierarchy and return:
    (world_rotations, world_positions, skinning_delta_dual_quats, local_bend_angles_deg).
    """
    bones = skeleton.bones
    ji = skeleton.joint_index
    n = len(bones)
    q_world: list[Quat] = [(1.0, 0.0, 0.0, 0.0)] * n
    t_world: list[Vec] = [(0.0, 0.0, 0.0)] * n
    skin_dqs: list[DualQuat] = [((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))] * n
    bend_angles: dict[str, float] = {}

    for idx, bone in enumerate(bones):
        rot_deg = pose.bone_rotations_deg.get(bone.name, (0.0, 0.0, 0.0))
        q_loc = quat_from_euler_deg(rot_deg[0], rot_deg[1], rot_deg[2])

        if bone.parent is None:
            t_w = _v_add(bone.head, pose.root_translation)
            q_w = q_loc
        else:
            p_idx = ji[bone.parent]
            p_head = bones[p_idx].head
            rest_offset = _v_sub(bone.head, p_head)
            t_w = _v_add(t_world[p_idx], quat_rotate(q_world[p_idx], rest_offset))
            if pose.gaze_target is not None and bone.name in ("eye_l", "eye_r"):
                q_gaze = _eye_gaze_local_quat(t_w, q_world[p_idx], pose.gaze_target)
                q_loc = quat_norm(quat_mul(q_gaze, q_loc))
            q_w = quat_norm(quat_mul(q_world[p_idx], q_loc))

        q_world[idx] = q_w
        t_world[idx] = t_w
        bend_angles[bone.name] = _quat_angle_deg(q_loc)

        # Skinning delta transform: v' = R(q_w) * (v - h_bind) + t_w
        #                              = R(q_w) * v + (t_w - R(q_w) * h_bind)
        rot_h = quat_rotate(q_w, bone.head)
        t_delta = _v_sub(t_w, rot_h)
        skin_dqs[idx] = dual_quat_from_rt(q_w, t_delta)

    return q_world, t_world, skin_dqs, bend_angles


def _recompute_smooth_normals(vertices: list[Vec], triangles: list[Tri]) -> list[Vec]:
    """Compute area-weighted smooth per-vertex normals."""
    n = len(vertices)
    nx = [0.0] * n
    ny = [0.0] * n
    nz = [0.0] * n

    for a, b, c in triangles:
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        e1x, e1y, e1z = bx - ax, by - ay, bz - az
        e2x, e2y, e2z = cx - ax, cy - ay, cz - az
        fnx = e1y * e2z - e1z * e2y
        fny = e1z * e2x - e1x * e2z
        fnz = e1x * e2y - e1y * e2x
        nx[a] += fnx
        ny[a] += fny
        nz[a] += fnz
        nx[b] += fnx
        ny[b] += fny
        nz[b] += fnz
        nx[c] += fnx
        ny[c] += fny
        nz[c] += fnz

    out: list[Vec] = []
    for i in range(n):
        length = math.sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i])
        if length < 1e-12:
            out.append((0.0, 0.0, 1.0))
        else:
            inv = 1.0 / length
            out.append((nx[i] * inv, ny[i] * inv, nz[i] * inv))
    return out


def apply_pose_dqs(
    parts: list[Any],
    skeleton: Skeleton,
    pose: PoseSpec,
    *,
    ground_z: float | None = 0.0,
) -> list[Any]:
    """Pose all mesh parts using FACS blendshapes -> PSD corrective bulge -> DQS -> ground IK.

    Returns new posed copies of all parts preserving .name, .category, .material, .uvs,
    .joints, .weights, .morph_targets (and recomputing .normals if present).
    """
    if not parts:
        return []

    pose_is_identity_skel = (
        (not pose.bone_rotations_deg or all(r == (0.0, 0.0, 0.0) for r in pose.bone_rotations_deg.values()))
        and pose.root_translation == (0.0, 0.0, 0.0)
        and pose.gaze_target is None
    )

    if pose_is_identity_skel:
        skin_dqs: list[DualQuat] = []
        active_psd: list[tuple[Vec, float, float, float, int]] = []
    else:
        _, _, skin_dqs, bend_angles = compute_pose_transforms(skeleton, pose)

        # Precompute active PSD corrective entries (only joints bent > 15 degrees)
        max_z = max(max(b.head[2], b.tail[2]) for b in skeleton.bones)
        min_z = min(min(b.head[2], b.tail[2]) for b in skeleton.bones)
        scale = max((max_z - min_z) / 1.74, 0.1)

        active_psd = []
        for b_name, (rad_base, amp_base) in _PSD_JOINTS.items():
            if b_name not in skeleton.joint_index:
                continue
            ang = bend_angles.get(b_name, 0.0)
            if ang > 15.0:
                activation = min(1.0, (ang - 15.0) / 90.0)
                rad = rad_base * scale
                amp = amp_base * scale * activation
                sigma2 = (0.55 * rad) ** 2
                jc = skeleton.bones[skeleton.joint_index[b_name]].head
                side = _bone_side(b_name)
                active_psd.append((jc, rad * rad, 1.0 / sigma2, amp, side))

    active_facs = [
        (name, float(w))
        for name, w in pose.facs_weights.items()
        if abs(float(w)) > 1e-8
    ]

    posed_parts: list[Any] = []
    posed_vert_lists: list[list[Vec]] = []
    global_min_z = float("inf")
    _exp = math.exp
    _sqrt = math.sqrt

    for part in parts:
        is_dict = isinstance(part, dict)
        mesh: Mesh = part["mesh"] if is_dict else part.mesh
        base_verts = mesh.vertices
        n_v = len(base_verts)

        # 1. Apply FACS morph targets BEFORE skeletal skinning
        morph_targets = (
            part.get("morph_targets") if is_dict else getattr(part, "morph_targets", None)
        )
        part_deformed = False
        if active_facs and morph_targets:
            vx_arr = [v[0] for v in base_verts]
            vy_arr = [v[1] for v in base_verts]
            vz_arr = [v[2] for v in base_verts]
            for f_name, f_weight in active_facs:
                deltas = morph_targets.get(f_name)
                if not deltas or len(deltas) != n_v:
                    continue
                part_deformed = True
                for i, (dx, dy, dz) in enumerate(deltas):
                    if dx != 0.0 or dy != 0.0 or dz != 0.0:
                        vx_arr[i] += dx * f_weight
                        vy_arr[i] += dy * f_weight
                        vz_arr[i] += dz * f_weight
            deformed = [(vx_arr[i], vy_arr[i], vz_arr[i]) for i in range(n_v)] if part_deformed else list(base_verts)
        else:
            deformed = list(base_verts)

        # 2. Apply Pose Space Deformation (PSD) corrective bulge near bent elbows/knees/shoulders
        if active_psd and deformed:
            part_deformed = True
            for i in range(n_v):
                vx, vy, vz = deformed[i]
                ox = oy = oz = 0.0
                for (jcx, jcy, jcz), rad2, inv_sig2, amp, side in active_psd:
                    if side == 1 and vx < -0.02 * scale:
                        continue
                    if side == -1 and vx > 0.02 * scale:
                        continue
                    dx = vx - jcx
                    dy = vy - jcy
                    dz = vz - jcz
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 >= rad2 or d2 < 1e-10:
                        continue
                    g = _exp(-d2 * inv_sig2) * amp
                    inv_d = 1.0 / _sqrt(d2)
                    ox += dx * inv_d * g
                    oy += dy * inv_d * g
                    oz += dz * inv_d * g
                if ox != 0.0 or oy != 0.0 or oz != 0.0:
                    deformed[i] = (vx + ox, vy + oy, vz + oz)

        # 3. Ensure skin weights exist and apply Dual-Quaternion Skinning (DQS)
        joints = part.get("joints") if is_dict else getattr(part, "joints", None)
        weights = part.get("weights") if is_dict else getattr(part, "weights", None)
        if not joints or not weights or len(joints) != n_v or len(weights) != n_v:
            joints, weights = compute_geodesic_skin_weights(base_verts, skeleton)

        if pose_is_identity_skel:
            posed_verts = deformed
            for pv in posed_verts:
                if pv[2] < global_min_z:
                    global_min_z = pv[2]
        else:
            part_deformed = True
            posed_verts = []
            for i in range(n_v):
                pv = dqs_blend_and_transform(deformed[i], joints[i], weights[i], skin_dqs)
                if pv[2] < global_min_z:
                    global_min_z = pv[2]
                posed_verts.append(pv)

        posed_vert_lists.append(posed_verts)
        posed_parts.append((part, is_dict, mesh, joints, weights, part_deformed))

    # 4. Analytical foot-to-ground contact snap (zero floating / sinking)
    ground_dz = 0.0
    if ground_z is not None and math.isfinite(global_min_z):
        ground_dz = float(ground_z) - global_min_z

    result: list[Any] = []
    for (part, is_dict, mesh, joints, weights, part_deformed), posed_verts in zip(posed_parts, posed_vert_lists):
        if ground_dz != 0.0:
            final_verts = [(vx, vy, vz + ground_dz) for vx, vy, vz in posed_verts]
        else:
            final_verts = posed_verts

        new_mesh = Mesh(
            vertices=final_verts,
            triangles=list(mesh.triangles),
            kind=mesh.kind,
            dims=mesh.dims,
        )

        if is_dict:
            out = dict(part)
            out["mesh"] = new_mesh
            out["joints"] = joints
            out["weights"] = weights
            if out.get("normals") is not None:
                if part_deformed or len(out["normals"]) != len(final_verts):
                    out["normals"] = _recompute_smooth_normals(final_verts, new_mesh.triangles)
                else:
                    out["normals"] = list(out["normals"])
            result.append(out)
        else:
            out = copy.copy(part)
            out.mesh = new_mesh
            if hasattr(out, "joints"):
                out.joints = joints
            if hasattr(out, "weights"):
                out.weights = weights
            orig_normals = getattr(out, "normals", None)
            if orig_normals is not None:
                if part_deformed or len(orig_normals) != len(final_verts):
                    out.normals = _recompute_smooth_normals(final_verts, new_mesh.triangles)
                else:
                    out.normals = list(orig_normals)
            result.append(out)

    return result


# ---------------------------------------------------------------------------
# Named Pose Presets
# ---------------------------------------------------------------------------

POSE_PRESETS: dict[str, PoseSpec] = {
    "a_pose": PoseSpec(
        name="a_pose",
        root_translation=(0.0, 0.0, 0.0),
        bone_rotations_deg={},
        facs_weights={},
        gaze_target=None,
    ),
    "contrapposto": PoseSpec(
        name="contrapposto",
        root_translation=(0.0, 0.0, 0.0),
        bone_rotations_deg={
            "pelvis": (0.0, -4.0, 5.0),
            "spine_1": (0.0, 3.0, -3.0),
            "spine_2": (0.0, 2.0, -4.0),
            "neck_1": (2.0, -1.0, 4.0),
            "head": (1.0, -2.0, 6.0),
            "clavicle_l": (0.0, 3.0, 0.0),
            "upper_arm_l": (4.0, 14.0, 0.0),
            "forearm_l": (-18.0, 0.0, 0.0),
            "clavicle_r": (0.0, -2.0, 0.0),
            "upper_arm_r": (-3.0, -12.0, 0.0),
            "forearm_r": (-12.0, 0.0, 0.0),
            "thigh_l": (-10.0, 3.0, 5.0),
            "shin_l": (16.0, 0.0, 0.0),
            "foot_l": (-6.0, 0.0, 0.0),
            "thigh_r": (2.0, -3.0, -2.0),
            "shin_r": (3.0, 0.0, 0.0),
        },
        facs_weights={
            "mouthSmileLeft": 0.25,
            "mouthSmileRight": 0.25,
            "cheekSquintLeft": 0.12,
            "cheekSquintRight": 0.12,
        },
        gaze_target=(0.15, -2.5, 1.64),
    ),
    "hero_portrait": PoseSpec(
        name="hero_portrait",
        root_translation=(0.0, 0.0, 0.0),
        bone_rotations_deg={
            "pelvis": (0.0, 0.0, -6.0),
            "spine_2": (-3.0, 0.0, -6.0),
            "spine_3": (-2.0, 0.0, -5.0),
            "neck_1": (-2.0, 0.0, 8.0),
            "head": (-3.0, 2.0, 10.0),
            "upper_arm_l": (4.0, 16.0, 0.0),
            "forearm_l": (-22.0, 0.0, 0.0),
            "upper_arm_r": (4.0, -16.0, 0.0),
            "forearm_r": (-22.0, 0.0, 0.0),
        },
        facs_weights=dict(EXPRESSION_PRESETS["warm_smile"]),
        gaze_target=(0.0, -2.5, 1.64),
    ),
    "stride": PoseSpec(
        name="stride",
        root_translation=(0.0, 0.0, 0.0),
        bone_rotations_deg={
            "pelvis": (2.0, 3.0, -8.0),
            "spine_1": (2.0, -1.0, 4.0),
            "spine_2": (3.0, -2.0, 6.0),
            "spine_3": (2.0, -1.0, 5.0),
            "neck_1": (-2.0, 0.0, -5.0),
            "head": (-2.0, 0.0, -4.0),
            "thigh_l": (-24.0, 0.0, 0.0),
            "shin_l": (14.0, 0.0, 0.0),
            "foot_l": (8.0, 0.0, 0.0),
            "thigh_r": (20.0, 0.0, 0.0),
            "shin_r": (26.0, 0.0, 0.0),
            "foot_r": (-18.0, 0.0, 0.0),
            "upper_arm_r": (-18.0, -14.0, 0.0),
            "forearm_r": (-28.0, 0.0, 0.0),
            "upper_arm_l": (16.0, 14.0, 0.0),
            "forearm_l": (-16.0, 0.0, 0.0),
        },
        facs_weights={
            "browDownLeft": 0.25,
            "browDownRight": 0.25,
            "eyeSquintLeft": 0.18,
            "eyeSquintRight": 0.18,
        },
        gaze_target=(0.0, -4.0, 1.60),
    ),
    "relaxed": PoseSpec(
        name="relaxed",
        root_translation=(0.0, 0.0, 0.0),
        bone_rotations_deg={
            "spine_1": (2.0, 0.0, 0.0),
            "spine_2": (3.0, 0.0, 0.0),
            "neck_1": (3.0, 0.0, 0.0),
            "head": (-2.0, 1.0, 2.0),
            "upper_arm_l": (2.0, 18.0, 0.0),
            "forearm_l": (-14.0, 0.0, 0.0),
            "upper_arm_r": (2.0, -18.0, 0.0),
            "forearm_r": (-14.0, 0.0, 0.0),
            "thigh_l": (-3.0, 1.0, 2.0),
            "shin_l": (6.0, 0.0, 0.0),
            "thigh_r": (-3.0, -1.0, -2.0),
            "shin_r": (6.0, 0.0, 0.0),
        },
        facs_weights={
            "mouthSmileLeft": 0.18,
            "mouthSmileRight": 0.18,
        },
        gaze_target=(0.0, -2.5, 1.62),
    ),
}

__all__ = [
    "Bone",
    "DualQuat",
    "EXPRESSION_DESCRIPTIONS",
    "EXPRESSION_LABELS",
    "EXPRESSION_PRESETS",
    "FACS_52_NAMES",
    "HUMANOID_BONE_COUNT",
    "POSE_PRESETS",
    "PoseSpec",
    "Quat",
    "Skeleton",
    "apply_pose_dqs",
    "build_facs_52_blendshapes",
    "build_humanoid_skeleton",
    "compute_geodesic_skin_weights",
    "compute_pose_transforms",
    "dqs_blend_and_transform",
    "dual_quat_from_rt",
    "quat_conj",
    "quat_from_euler_deg",
    "quat_mul",
    "quat_norm",
    "quat_rotate",
    "skin_mesh_part",
    "validate_skin_weights",
]
