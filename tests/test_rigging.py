"""Unit tests for software_factory.rigging (Wave 3 Skeletal Rigging)."""

from __future__ import annotations

import json
import math
import time
import unittest
from dataclasses import dataclass, field
from typing import Any

from software_factory.mesh import Mesh, Vec, cyl_mesh, sphere_mesh
from software_factory.rigging import (
    EXPRESSION_DESCRIPTIONS,
    EXPRESSION_LABELS,
    EXPRESSION_PRESETS,
    FACS_52_NAMES,
    HUMANOID_BONE_COUNT,
    POSE_PRESETS,
    Bone,
    PoseSpec,
    Skeleton,
    apply_pose_dqs,
    build_facs_52_blendshapes,
    build_humanoid_skeleton,
    compute_geodesic_skin_weights,
    compute_pose_transforms,
    dqs_blend_and_transform,
    dual_quat_from_rt,
    quat_from_euler_deg,
    quat_mul,
    quat_rotate,
    skin_mesh_part,
    validate_skin_weights,
)


@dataclass
class FakeMeshPart:
    name: str
    category: str
    material: str
    mesh: Mesh
    uvs: list[tuple[float, float]] = field(default_factory=list)
    normals: list[Vec] | None = None
    tangents: list[tuple[float, float, float, float]] | None = None
    joints: list[tuple[int, int, int, int]] | None = None
    weights: list[tuple[float, float, float, float]] | None = None
    morph_targets: dict[str, list[Vec]] | None = None


def _build_synthetic_humanoid_parts(head_segments: int = 32) -> tuple[list[FakeMeshPart], dict[str, float]]:
    """Build a multi-part synthetic humanoid in Z-up space (height ~1.74m, feet at z=0)."""
    landmarks_z = {
        "ankle": 0.078,
        "knee": 0.496,
        "pelvis": 0.914,
        "waist": 1.053,
        "chest": 1.279,
        "shoulder": 1.423,
        "neck_base": 1.453,
        "chin": 1.522,
        "mouth": 1.566,
        "nose": 1.604,
        "eye": 1.639,
        "brow": 1.662,
        "crown": 1.740,
    }

    # Head sphere centered at (0, 0, 1.631) with radius 0.109 -> z in [1.522, 1.740]
    head_mesh = sphere_mesh(0.109, segments=head_segments)
    head_mesh.vertices = [(x * 0.82, y * 0.94, z + 1.631) for (x, y, z) in head_mesh.vertices]

    # Torso + limbs body mesh
    body = Mesh(kind="body")
    # Torso cylinder (z from 0.88 to 1.46)
    torso = cyl_mesh(0.135, 0.58, segments=24)
    body.add(torso, (0.0, 0.0, 1.17))

    # Left & right legs (z from 0.0 to 0.88)
    for sgn in (1.0, -1.0):
        leg = cyl_mesh(0.060, 0.88, segments=16)
        body.add(leg, (sgn * 0.095, 0.0, 0.44))
        # Foot touching z=0.0
        foot = cyl_mesh(0.042, 0.08, segments=12)
        body.add(foot, (sgn * 0.095, -0.07, 0.04))

    # Left & right arms along A-pose diagonal
    for sgn in (1.0, -1.0):
        for step in range(8):
            frac = step / 7.0
            ax = sgn * (0.21 + 0.30 * frac)
            az = 1.41 - 0.46 * frac
            seg = sphere_mesh(0.044, segments=12)
            body.add(seg, (ax, 0.0, az))

    head_part = FakeMeshPart(
        name="head",
        category="anatomy",
        material="skin",
        mesh=head_mesh,
        uvs=[(0.5, 0.5)] * len(head_mesh.vertices),
        normals=[(0.0, 0.0, 1.0)] * len(head_mesh.vertices),
    )
    body_part = FakeMeshPart(
        name="body",
        category="anatomy",
        material="skin",
        mesh=body,
        uvs=[(0.5, 0.5)] * len(body.vertices),
        normals=[(0.0, 0.0, 1.0)] * len(body.vertices),
    )
    return [head_part, body_part], landmarks_z


class TestSkeleton65(unittest.TestCase):
    def test_exact_65_bones_acyclic_topological_order(self) -> None:
        skel = build_humanoid_skeleton()
        self.assertEqual(len(skel.bones), HUMANOID_BONE_COUNT)
        self.assertEqual(len(skel.bones), 65)
        self.assertEqual(len(skel.inverse_bind_matrices), 65)
        self.assertEqual(len(skel.joint_index), 65)

        names = [b.name for b in skel.bones]
        self.assertEqual(len(set(names)), 65, "Bone names must be unique")
        self.assertEqual(names[0], "root")
        self.assertIsNone(skel.bones[0].parent)

        # Parent-before-child topological ordering & acyclicity
        seen: dict[str, int] = {}
        for idx, bone in enumerate(skel.bones):
            self.assertEqual(skel.joint_index[bone.name], idx)
            if idx == 0:
                self.assertIsNone(bone.parent)
            else:
                self.assertIsNotNone(bone.parent)
                self.assertIn(bone.parent, seen, f"Parent {bone.parent} must appear before {bone.name}")
                self.assertLess(seen[bone.parent], idx)
            seen[bone.name] = idx

        # Verify all expected bone families exist
        expected_core = {
            "root", "pelvis", "spine_1", "spine_2", "spine_3",
            "neck_1", "neck_2", "head", "jaw", "eye_l", "eye_r",
            "upper_eyelid_l", "upper_eyelid_r", "lower_eyelid_l", "lower_eyelid_r",
            "tongue_1", "tongue_2",
            "clavicle_l", "upper_arm_l", "forearm_l", "hand_l",
            "clavicle_r", "upper_arm_r", "forearm_r", "hand_r",
            "hips_l", "thigh_l", "shin_l", "foot_l", "toe_l",
            "hips_r", "thigh_r", "shin_r", "foot_r", "toe_r",
        }
        self.assertTrue(expected_core.issubset(set(names)))
        for side in ("l", "r"):
            for finger in ("thumb", "index", "middle", "ring", "pinky"):
                for seg in (1, 2, 3):
                    self.assertIn(f"{finger}_{seg}_{side}", names)

        # Verify left bones have x > 0 and right bones have x < 0
        self.assertGreater(skel.bones[skel.joint_index["upper_arm_l"]].head[0], 0.0)
        self.assertLess(skel.bones[skel.joint_index["upper_arm_r"]].head[0], 0.0)
        self.assertGreater(skel.bones[skel.joint_index["thigh_l"]].head[0], 0.0)
        self.assertLess(skel.bones[skel.joint_index["thigh_r"]].head[0], 0.0)

        # Verify JSON-serializable export
        data = skel.to_dict()
        self.assertEqual(data["bone_count"], 65)
        self.assertEqual(len(data["bones"]), 65)
        self.assertEqual(len(data["inverse_bind_matrices"]), 65)
        encoded = json.dumps(data)
        self.assertGreater(len(encoded), 1000)

    def test_inverse_bind_matrices_gltf_yup_col_major(self) -> None:
        skel = build_humanoid_skeleton(height=1.80)
        for bone, mat in zip(skel.bones, skel.inverse_bind_matrices):
            self.assertEqual(len(mat), 16)
            for val in mat:
                self.assertTrue(math.isfinite(val))
            # Column-major pure inverse translation:
            # Z-up (hx, hy, hz) -> Y-up (hx, hz, -hy) -> inverse translation (-hx, -hz, +hy)
            hx, hy, hz = bone.head
            self.assertEqual(mat[:12], (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0))
            self.assertAlmostEqual(mat[12], -hx, places=9)
            self.assertAlmostEqual(mat[13], -hz, places=9)
            self.assertAlmostEqual(mat[14], hy, places=9)
            self.assertEqual(mat[15], 1.0)

            # Verify IBM * [head_yup, 1]^T == [0, 0, 0, 1]^T
            yup_x, yup_y, yup_z = hx, hz, -hy
            rx = mat[0] * yup_x + mat[4] * yup_y + mat[8] * yup_z + mat[12]
            ry = mat[1] * yup_x + mat[5] * yup_y + mat[9] * yup_z + mat[13]
            rz = mat[2] * yup_x + mat[6] * yup_y + mat[10] * yup_z + mat[14]
            self.assertAlmostEqual(rx, 0.0, places=9)
            self.assertAlmostEqual(ry, 0.0, places=9)
            self.assertAlmostEqual(rz, 0.0, places=9)

    def test_custom_proportions_landmarks_and_anchors(self) -> None:
        skel_tall = build_humanoid_skeleton(
            height=1.95,
            shoulder_width=1.2,
            head_size=1.1,
            landmarks_z={"crown": 1.98, "knee": 0.55},
            anchors={"shoulder_l": (0.26, 0.0, 1.60)},
        )
        self.assertEqual(len(skel_tall.bones), 65)
        self.assertAlmostEqual(skel_tall.bones[skel_tall.joint_index["head"]].tail[2], 1.98, places=6)
        self.assertAlmostEqual(skel_tall.bones[skel_tall.joint_index["shin_l"]].head[2], 0.55, places=6)
        self.assertAlmostEqual(skel_tall.bones[skel_tall.joint_index["upper_arm_l"]].head[0], 0.26, places=6)


class TestGeodesicSkinWeights(unittest.TestCase):
    def test_normalization_and_validation(self) -> None:
        skel = build_humanoid_skeleton()
        parts, _ = _build_synthetic_humanoid_parts(head_segments=16)

        for part in parts:
            skinned = skin_mesh_part(part, skel)
            self.assertIsNone(part.joints, "Original part should not be mutated")
            self.assertIsNotNone(skinned.joints)
            self.assertIsNotNone(skinned.weights)
            self.assertEqual(len(skinned.joints), len(part.mesh.vertices))
            self.assertEqual(len(skinned.weights), len(part.mesh.vertices))

            ok, errs = validate_skin_weights(skinned.joints, skinned.weights, len(skel.bones))
            self.assertTrue(ok, f"Skin validation failed: {errs}")

            for jt, wt in zip(skinned.joints, skinned.weights):
                self.assertAlmostEqual(sum(wt), 1.0, delta=1e-6)
                for j, w in zip(jt, wt):
                    self.assertGreaterEqual(j, 0)
                    self.assertLess(j, len(skel.bones))
                    self.assertGreaterEqual(w, 0.0)

        # Negative validation tests
        ok_bad_idx, errs_idx = validate_skin_weights([(99, 0, 0, 0)], [(1.0, 0.0, 0.0, 0.0)], 65)
        self.assertFalse(ok_bad_idx)
        self.assertTrue(errs_idx)

        ok_bad_sum, _ = validate_skin_weights([(1, 0, 0, 0)], [(0.5, 0.0, 0.0, 0.0)], 65)
        self.assertFalse(ok_bad_sum)

        ok_bad_neg, _ = validate_skin_weights([(1, 2, 0, 0)], [(1.2, -0.2, 0.0, 0.0)], 65)
        self.assertFalse(ok_bad_neg)

    def test_anatomical_side_affinity_and_cross_limb_isolation(self) -> None:
        skel = build_humanoid_skeleton()
        ji = skel.joint_index

        probe_verts: list[Vec] = [
            skel.bones[ji["forearm_l"]].head,   # 0: left elbow
            skel.bones[ji["forearm_r"]].head,   # 1: right elbow
            skel.bones[ji["thigh_l"]].tail,     # 2: left knee
            skel.bones[ji["thigh_r"]].tail,     # 3: right knee
            (0.0, -0.09, 1.18),                 # 4: torso front center
            (0.0, -0.08, 1.65),                 # 5: face/head center
        ]
        joints, weights = compute_geodesic_skin_weights(probe_verts, skel)
        ok, errs = validate_skin_weights(joints, weights, len(skel.bones))
        self.assertTrue(ok, str(errs))

        def dominant_names(idx: int) -> dict[str, float]:
            return {
                skel.bones[j].name: w
                for j, w in zip(joints[idx], weights[idx])
                if w > 1e-4
            }

        # Left elbow -> only left arm bones, no right side, no spine
        left_arm = dominant_names(0)
        self.assertTrue(all(n.endswith("_l") for n in left_arm), f"Unexpected bones on left arm: {left_arm}")
        self.assertGreater(left_arm.get("forearm_l", 0.0) + left_arm.get("upper_arm_l", 0.0), 0.95)

        # Right elbow -> only right arm bones
        right_arm = dominant_names(1)
        self.assertTrue(all(n.endswith("_r") for n in right_arm), f"Unexpected bones on right arm: {right_arm}")
        self.assertGreater(right_arm.get("forearm_r", 0.0) + right_arm.get("upper_arm_r", 0.0), 0.95)

        # Left knee -> left leg only
        left_leg = dominant_names(2)
        self.assertTrue(all(n.endswith("_l") for n in left_leg), f"Unexpected bones on left leg: {left_leg}")
        self.assertGreater(left_leg.get("thigh_l", 0.0) + left_leg.get("shin_l", 0.0), 0.95)

        # Right knee -> right leg only
        right_leg = dominant_names(3)
        self.assertTrue(all(n.endswith("_r") for n in right_leg), f"Unexpected bones on right leg: {right_leg}")
        self.assertGreater(right_leg.get("thigh_r", 0.0) + right_leg.get("shin_r", 0.0), 0.95)

        # Torso front -> spine/pelvis, zero arm/leg/head
        torso = dominant_names(4)
        self.assertTrue(
            all(n.startswith(("spine_", "pelvis", "hips_")) for n in torso),
            f"Unexpected bones on torso: {torso}",
        )

        # Head -> head/neck/face bones only
        head = dominant_names(5)
        self.assertTrue(
            all(n in ("head", "jaw", "neck_2", "eye_l", "eye_r", "upper_eyelid_l", "upper_eyelid_r", "lower_eyelid_l", "lower_eyelid_r", "tongue_1", "tongue_2") for n in head),
            f"Unexpected bones on head: {head}",
        )


class TestFACS52Blendshapes(unittest.TestCase):
    def test_exact_52_names_all_nonzero_localized_and_fast(self) -> None:
        self.assertEqual(len(FACS_52_NAMES), 52)
        self.assertEqual(len(set(FACS_52_NAMES)), 52)

        # Build a realistic ~6,000+ vertex combined humanoid mesh
        parts, landmarks_z = _build_synthetic_humanoid_parts(head_segments=48)
        combined_verts = list(parts[0].mesh.vertices) + list(parts[1].mesh.vertices)
        # Pad body with extra torso/leg rings to test realistic 6,000+ vertex speed
        extra_body = cyl_mesh(0.11, 0.80, segments=64)
        for rep in range(32):
            z_off = 0.20 + rep * 0.035
            combined_verts.extend((x, y, z_off) for (x, y, _) in extra_body.vertices)
        self.assertGreater(len(combined_verts), 5000)

        t0 = time.perf_counter()
        shapes = build_facs_52_blendshapes(combined_verts, landmarks_z, {})
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(shapes), 52)
        self.assertEqual(set(shapes.keys()), set(FACS_52_NAMES))
        self.assertLess(elapsed, 0.50, f"FACS 52 generation took {elapsed:.3f}s (expected <0.50s)")

        z_chin = landmarks_z["chin"]
        below_head_indices = [i for i, v in enumerate(combined_verts) if v[2] < z_chin - 0.065]
        self.assertGreater(len(below_head_indices), 1000)

        for name in FACS_52_NAMES:
            deltas = shapes[name]
            self.assertEqual(len(deltas), len(combined_verts))
            max_mag = max(math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in deltas)
            self.assertGreaterEqual(
                max_mag,
                0.0015,
                f"FACS target {name!r} has too small peak displacement: {max_mag:.6f}m",
            )
            self.assertLessEqual(
                max_mag,
                0.025,
                f"FACS target {name!r} has excessive peak displacement: {max_mag:.6f}m",
            )
            # Strictly zero below head region
            for bi in below_head_indices[::17]:
                self.assertEqual(
                    deltas[bi],
                    (0.0, 0.0, 0.0),
                    f"FACS target {name!r} leaked onto non-head vertex z={combined_verts[bi][2]:.3f}",
                )

    def test_facs_52_sparse_head_fallback_nonzero(self) -> None:
        # Very coarse 8-segment sphere head: ensures fallback prevents any all-zero target
        head = sphere_mesh(0.105, segments=8)
        verts = [(x, y, z + 1.63) for (x, y, z) in head.vertices]
        shapes = build_facs_52_blendshapes(verts, {"chin": 1.525, "crown": 1.735}, {})
        self.assertEqual(len(shapes), 52)
        for name, deltas in shapes.items():
            max_mag = max(math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in deltas)
            self.assertGreater(max_mag, 0.001, f"Coarse head fallback failed for {name!r}")

    def test_expression_presets_valid(self) -> None:
        expected = {
            "neutral", "warm_smile", "laughing", "focused", "surprised",
            "skeptical", "determined", "sad", "angry", "tired",
        }
        self.assertEqual(set(EXPRESSION_PRESETS.keys()), expected)
        self.assertEqual(set(EXPRESSION_LABELS.keys()), expected)
        self.assertEqual(set(EXPRESSION_DESCRIPTIONS.keys()), expected)

        facs_set = set(FACS_52_NAMES)
        for preset_name, weights in EXPRESSION_PRESETS.items():
            self.assertTrue(EXPRESSION_LABELS[preset_name].strip())
            self.assertTrue(EXPRESSION_DESCRIPTIONS[preset_name].strip())
            for k, w in weights.items():
                self.assertIn(k, facs_set, f"Unknown FACS key {k!r} in preset {preset_name!r}")
                self.assertGreaterEqual(w, 0.0)
                self.assertLessEqual(w, 1.0)
            if preset_name != "neutral":
                self.assertGreater(len(weights), 0)


class TestDualQuaternionSkinningAndPosing(unittest.TestCase):
    def test_quaternion_and_dual_quaternion_identities(self) -> None:
        q = quat_from_euler_deg(0.0, 0.0, 90.0)
        rot = quat_rotate(q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(rot[0], 0.0, places=6)
        self.assertAlmostEqual(rot[1], 1.0, places=6)
        self.assertAlmostEqual(rot[2], 0.0, places=6)

        # Composition check
        q2 = quat_mul(q, q)  # 180 deg around Z
        rot2 = quat_rotate(q2, (1.0, 2.0, 3.0))
        self.assertAlmostEqual(rot2[0], -1.0, places=6)
        self.assertAlmostEqual(rot2[1], -2.0, places=6)
        self.assertAlmostEqual(rot2[2], 3.0, places=6)

        # Dual quaternion rigid transform + antipodality check
        dq_pos = dual_quat_from_rt(q, (0.5, -0.25, 1.0))
        dq_neg = (tuple(-c for c in dq_pos[0]), tuple(-c for c in dq_pos[1]))
        v = (1.0, 0.0, 0.0)
        res = dqs_blend_and_transform(v, (0, 1, 0, 0), (0.5, 0.5, 0.0, 0.0), [dq_pos, dq_neg])
        # Expect quat_rotate(q, (1,0,0)) + (0.5, -0.25, 1.0) = (0.5, 0.75, 1.0)
        self.assertAlmostEqual(res[0], 0.5, places=6)
        self.assertAlmostEqual(res[1], 0.75, places=6)
        self.assertAlmostEqual(res[2], 1.0, places=6)

    def test_dqs_preserves_limb_volume_vs_naive_lbs_collapse(self) -> None:
        # 2-bone twist joint: bone 0 fixed, bone 1 twisted 160 degrees around Z axis
        q0 = (1.0, 0.0, 0.0, 0.0)
        q1 = quat_from_euler_deg(0.0, 0.0, 160.0)
        dq0 = dual_quat_from_rt(q0, (0.0, 0.0, 0.0))
        dq1 = dual_quat_from_rt(q1, (0.0, 0.0, 0.0))
        skin_dqs = [dq0, dq1]

        ring_radius = 0.05
        n_pts = 16
        dqs_radii: list[float] = []
        lbs_radii: list[float] = []
        for k in range(n_pts):
            ang = 2.0 * math.pi * k / n_pts
            v = (ring_radius * math.cos(ang), ring_radius * math.sin(ang), 0.25)

            # DQS at 50/50 joint blend
            v_dqs = dqs_blend_and_transform(v, (0, 1, 0, 0), (0.5, 0.5, 0.0, 0.0), skin_dqs)
            dqs_radii.append(math.hypot(v_dqs[0], v_dqs[1]))

            # Naive LBS at 50/50 joint blend: 0.5 * R0(v) + 0.5 * R1(v)
            v0 = quat_rotate(q0, v)
            v1 = quat_rotate(q1, v)
            v_lbs = (0.5 * (v0[0] + v1[0]), 0.5 * (v0[1] + v1[1]), 0.5 * (v0[2] + v1[2]))
            lbs_radii.append(math.hypot(v_lbs[0], v_lbs[1]))

        mean_dqs_r = sum(dqs_radii) / n_pts
        mean_lbs_r = sum(lbs_radii) / n_pts

        # DQS retains 100% of limb cross-section radius; LBS collapses to cos(80 deg) ~= 17.4%
        self.assertAlmostEqual(mean_dqs_r, ring_radius, delta=1e-6)
        self.assertLess(mean_lbs_r, ring_radius * 0.25)
        self.assertGreater(mean_dqs_r / mean_lbs_r, 5.0)

    def test_pose_presets_grounding_facs_psd_and_gaze(self) -> None:
        skel = build_humanoid_skeleton()
        parts, landmarks_z = _build_synthetic_humanoid_parts(head_segments=24)

        # Skin and attach FACS blendshapes to head
        head_part = skin_mesh_part(parts[0], skel)
        head_part.morph_targets = build_facs_52_blendshapes(head_part.mesh.vertices, landmarks_z, {})
        body_part = skin_mesh_part(parts[1], skel)
        rigged_parts = [head_part, body_part]

        # All 5 required presets exist and ground cleanly
        self.assertEqual(
            set(POSE_PRESETS.keys()),
            {"a_pose", "contrapposto", "hero_portrait", "stride", "relaxed"},
        )
        for preset_name, pose in POSE_PRESETS.items():
            posed = apply_pose_dqs(rigged_parts, skel, pose, ground_z=0.0)
            self.assertEqual(len(posed), len(rigged_parts))
            min_z = min(v[2] for p in posed for v in p.mesh.vertices)
            self.assertLessEqual(
                abs(min_z),
                0.0005,
                f"Preset {preset_name!r} failed ground contact: min_z={min_z:.6f}",
            )
            # Metadata & normals preserved/recomputed
            self.assertEqual(posed[0].name, "head")
            self.assertEqual(posed[0].material, "skin")
            self.assertEqual(len(posed[0].normals), len(posed[0].mesh.vertices))
            for nx, ny, nz in posed[0].normals[::11]:
                self.assertAlmostEqual(math.sqrt(nx * nx + ny * ny + nz * nz), 1.0, delta=1e-4)

        # Custom ground_z snap
        elevated = apply_pose_dqs(rigged_parts, skel, POSE_PRESETS["stride"], ground_z=0.35)
        min_z_elev = min(v[2] for p in elevated for v in p.mesh.vertices)
        self.assertAlmostEqual(min_z_elev, 0.35, delta=0.0005)

        # Measurable FACS deformation
        neutral_pose = PoseSpec(name="neutral_test", facs_weights={})
        laugh_pose = PoseSpec(name="laugh_test", facs_weights=dict(EXPRESSION_PRESETS["laughing"]))
        posed_neutral = apply_pose_dqs([head_part], skel, neutral_pose, ground_z=None)
        posed_laugh = apply_pose_dqs([head_part], skel, laugh_pose, ground_z=None)
        max_facs_diff = max(
            math.dist(v1, v2)
            for v1, v2 in zip(posed_neutral[0].mesh.vertices, posed_laugh[0].mesh.vertices)
        )
        self.assertGreater(max_facs_diff, 0.004, "FACS expression must measurably deform head mesh")

        # Measurable PSD corrective bulge when elbow bends > 15 degrees
        bend_pose = PoseSpec(name="elbow_bend", bone_rotations_deg={"forearm_l": (-95.0, 0.0, 0.0)})
        _, _, skin_dqs, bend_angles = compute_pose_transforms(skel, bend_pose)
        self.assertGreater(bend_angles["forearm_l"], 90.0)
        posed_with_psd = apply_pose_dqs([body_part], skel, bend_pose, ground_z=None)[0]
        # Compare against pure DQS without PSD
        pure_dqs_verts = [
            dqs_blend_and_transform(v, j, w, skin_dqs)
            for v, j, w in zip(body_part.mesh.vertices, body_part.joints, body_part.weights)
        ]
        max_psd_diff = max(
            math.dist(v1, v2)
            for v1, v2 in zip(posed_with_psd.mesh.vertices, pure_dqs_verts)
        )
        self.assertGreater(max_psd_diff, 0.001, "PSD bulge should trigger for >15 deg elbow bend")

        # Gaze target look-at rotates eye_l and eye_r toward left (+X) target
        gaze_pose = PoseSpec(name="gaze_left", gaze_target=(0.8, -1.5, 1.64))
        q_world, _, _, _ = compute_pose_transforms(skel, gaze_pose)
        eye_l_fwd = quat_rotate(q_world[skel.joint_index["eye_l"]], (0.0, -1.0, 0.0))
        eye_r_fwd = quat_rotate(q_world[skel.joint_index["eye_r"]], (0.0, -1.0, 0.0))
        self.assertGreater(eye_l_fwd[0], 0.25, f"eye_l should look toward +X, got {eye_l_fwd}")
        self.assertGreater(eye_r_fwd[0], 0.25, f"eye_r should look toward +X, got {eye_r_fwd}")


if __name__ == "__main__":
    unittest.main()
