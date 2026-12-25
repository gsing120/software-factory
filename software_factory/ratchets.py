"""Counts that may only get better. Core is the default; lanes are the explicit list."""

from __future__ import annotations

# Domain lanes and human-figure work: measured and reported, never failed.
LANE_MODULES: frozenset[str] = frozenset("""
    anything assembly blender_human blender_rust browse cloth cloth_tear combine conformal decay dsse
    facial_mocap factory_human_cycles fastlane forge3d gepa glsl_materials gpu head_morph human human_ab
    human_converged human_creative human_cycles human_denoise human_editor human_face human_groom human_groom2
    human_hqi human_jump human_neon_locked human_opus56 human_particles human_round2 human_round3 human_score
    human_skin human_teacher human_train human_v10 human_v3 human_v4 human_v5 human_v6 human_v7 human_v8
    human_v9 human_video humanoit_adapter humanoit_steal lipsync loops materials mesh multiview neon_techniques
    neural_bible neural_calibration neural_code neural_deform neural_particles neural_skin neural_skin_adapter
    neural_text neural_vision oneshot oneshot_recipes rattle_fs rattle_render rattle_train recall reel_editor
    render rigging rune_ui sandbox scene shield showfloor spatial_receipts subdiv taxonomy teardown tone_rhythm
    trace tripo_character tripo_character_v2 tripo_ultra visual_gates
""".split())


def is_lane(rel_path: str) -> bool:
    folder, _, name = rel_path.rpartition("/")
    return folder == "software_factory" and name.removesuffix(".py") in LANE_MODULES
