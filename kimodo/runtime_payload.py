"""Shared shipping allowlist. Developer fixtures, local jobs and grants stay out."""
from pathlib import Path
import ast

# License texts and the map of which file uses which; every engine bundle ships all three.
LICENSES = ("LICENSE", "LICENSE-APACHE", "LICENSING.md")
RUNTIME = (
    "motion_library.py", "motion_text.py", "motion_base_edit.py", "motion_grip_layout.py", "motion_scene_layout.py", "motion_versions.py",
    "motion_acceleration.py", "motion_selfclip_cuda.py", "motion_cpu_slots.py", "motion_landings.py", "motion_relative.py",
    "motion_surface_check.py", "motion_surface_fit.py", "motion_surface_trace.py", "motion_surface_palm.py", "motion_prop_support.py", "motion_task.py",
    "motion_way_walk.py", "motion_hand_arrival.py", "motion_own_times.py",
    "motion_way_path.py", "motion_seat_approach.py", "motion_load_clearance.py", "motion_corner.py", "motion_inside.py", "motion_reminders.py", "motion_hand_path.py", "motion_grasp.py", "motion_grasp_fit.py",
    "motion_grasp_pinch.py", "motion_pinch_search.py",
    "motion_grasp_offset.py", "motion_seat_support.py", "motion_seat_depth.py", "motion_panel_reach.py", "motion_body_touch.py", "motion_passage.py", "motion_passage_fit.py",
    "motion_lap_fit.py", "motion_lap_path.py", "motion_lap_pose.py", "motion_lap_geometry.py", "motion_hand_cross.py",
    "motion_lap_link.py", "motion_seat_back.py",
    "motion_hand_sweep.py", "motion_hand_review.py",
    "motion_palm_author.py", "motion_palm_plan.py", "motion_palm_draw.py", "motion_palm_plan_surface.py",
    "motion_palm_transfer.py", "motion_palm_fit.py",
    "motion_seat_advice.py", "motion_seat_balance.py", "motion_seat_fit.py", "motion_seat_geometry.py", "motion_seat_hands.py",
    "motion_seat_hang.py", "motion_seat_kinematics.py", "motion_seat_local.py", "motion_seat_rays.py", "motion_seat_repair.py", "motion_seat_review.py", "motion_seat_trajectory.py",
    "motion_phrasing.py",
    "motion_grasp_edges.py", "motion_grasp_contact.py", "motion_treads.py", "motion_arm_clearance.py", "motion_palm_pose.py", "motion_underhand.py",
    "motion_sequence.py", "motion_kneeling.py", "motion_kneel_brace.py", "guide/examples/ground-slide.json", "motion_selfclip_prefetch.py",
    "motion_braced_steps.py", "motion_slide.py",
    "guide/examples/grip-lift.json", "guide/examples/ankle-stretch.json", "guide/examples/ankle-wrap.json",
    "motion_geometry_cache.py", "motion_support_path.py", "motion_support_area.py", "motion_cpu_placement.py",
    "motion_focus.py", "motion_trial_request.py", "motion_surface_support.py", "motion_pickup.py",
    "motion_triangle_box.py", "motion_grasp_mesh.py", "motion_lean.py", "motion_reach.py",
    "ruyi_compute.py", "plugin.py", "engine.py", "motion_revise.py", "motion_quality.py", "motion_feet.py", "motion_repose.py",
    "motion_edit.py", "motion_hyperlink.py", "motion_scene.py", "motion_prompt_batch.py",
    "motion_audition.py", "motion_biomechanics.py", "motion_space.py", "motion_carried_box.py",
    "motion_reference_profile.py", "motion_intent.py", "motion_trajectory.py", "motion_phases.py", "motion_gestures.py",
    "motion_step.py", "motion_footprint.py", "motion_time_map.py", "motion_time_suggestion.py",
    "motion_queue.py", "motion_pose_pins.py", "motion_plan.py", "motion_pins.py", "motion_between.py", "motion_between_request.py", "motion_slips.py", "motion_fields.py", "motion_inputs.py", "motion_summary.py", "motion_trunk.py", "motion_recipes.py", "motion_keys.py",
    "motion_keys_solve.py", "motion_idle.py", "motion_ground.py", "motion_quiet.py", "motion_kit.py", "motion_kits.py", "motion_drive.py", "motion_continue.py", "motion_fit.py", "motion_fit_repair.py", "motion_fit_solve.py", "motion_craft.py",
    "motion_readback.py", "motion_steps.py", "motion_surface.py", "motion_surface_near.py", "motion_join.py",
    "motion_solids.py", "motion_rules.py", "motion_rules.json", "motion_prices.json", "motion_ways.py", "motion_skin.py", "motion_clearance.py", "motion_selfclip.py", "motion_around.py", "motion_interaction.py", "motion_fixes.py", "motion_findings.py", "motion_said.py",
    "motion_views.py", "motion_moments.py", "motion_picture.py", "motion_picture_issues.py", "motion_picture_fast.py", "motion_picture_blender.py",
    "motion_hits.py", "motion_throw.py", "motion_flight.py", "motion_run.py", "motion_warm.py",
    "motion_listing.py", "motion_short.py", "motion_contracts.py", "motion_origin.py", "motion_on_clip.py", "motion_timeline.py", "motion_alive.py", "motion_chains.py", "motion_carry.py", "motion_face.py", "motion_mask.py", "motion_speech.py", "motion_listen.py", "motion_perform.py",
    "motion_follow.py", "motion_follow_solve.py", "motion_follow_room.py", "motion_film.py",
    "motion_cast.py", "motion_cast_solve.py", "motion_cast_body.py", "motion_cast_check.py", "motion_cast_files.py", "motion_cast_join.py",
    "motion_cast_kit.py", "motion_mirror.py", "motion_cast_picture.py", "motion_cast_picture_blender.py", "motion_cast_blend.py", "motion_react.py",
    "motion_asset.py", "motion_asset_rig.py", "motion_asset_mend.py", "motion_asset_told.py", "motion_credits.py", "motion_asset_blender.py", "motion_asset_gltf.py",
    "motion_asset_access.py", "motion_asset_ue.py", "motion_asset_unreal.py",
    "ASSET_PLAN.md", "ASSETS.md", "ASSET_UE.md", "ASSET_BLENDER.md",
    "motion_editor_foot_lock.py", "motion_editor_cycle.py", "compose.py", "compose_objects.py", "bake.py", "unreal_import.py",
    "motion_take.py", "motion_rigs.py", "motion_body.py", "motion_view.py", "motion_glb.py",
    "motion_child.py", "motion_editor.py", "motion_editor_rig.py", "motion_editor_rig.gd", "motion_editor_fingers.py", "motion_editor_comparison.py",
    "motion_editor_blender.py", "motion_editor_ue.py", "motion_editor_godot.gd",
    "EDITORS.md", "MOTION_2.md", "verify_editors.py", "editor.py", "install.py", "registration.json", "preflight.py",
    "test_offline.py", "prepare_runtime.py", "requirements-win.txt", "requirements-light.txt", "NOTICE.md",
    "guide/examples/enter-driver-seat-car.json", "guide/examples/exit-driver-seat-car.json",
    "guide/examples/car-full-cycle.json", "guide/examples/car-full-cycle-low.json", "guide/examples/car-full-cycle-high.json", "guide/examples/enter-low-car-sit-first.json",
    "guide/examples/enter-tight-gap.json", "guide/examples/exit-low-car-both-feet.json",
    "guide/examples/enter-high-car-climb-in.json", "guide/examples/exit-high-car-climb-down.json",
    "guide/examples/exit-high-car-to-rear.json",
    "guide/examples/climb-through-window.json", "guide/examples/get-on-bicycle.json", "guide/examples/combat-roll-forward.json",
    "guide/examples/draw-sword-from-back.json", "guide/examples/dance-two-eights.json", "guide/examples/present-three-things.json",
    "guide/examples/read-bad-news.json", "guide/examples/turn-with-cape.json",
    "guide/examples/handshake-pass-cup.json", "guide/examples/slip-hook-stagger.json", "guide/examples/carry-crate-together.json",
    "guide/examples/pull-up-from-bench.json", "guide/examples/ride-together.json",
    "guide/examples/sword-combo-three-hits.json", "guide/examples/backflip-off-box.json",
    "guide/examples/ball-behind-back-spear-throw.json",
    "guide/examples/pick-up-cup.json", "guide/examples/floor-to-table.json", "guide/examples/pot-to-stove.json", "guide/examples/box-to-other-table.json",
    "guide/examples/lift-heavy-box-to-shelf.json", "guide/examples/cup-pick-drink-return.json",
    *("guide/actions/" + group + ".json" for group in ("home", "carry", "terrain", "combat", "social")),
    *("guide/" + topic + ".json" for topic in (
        "common-sense", "objects", "body-facts", "durations", "game-style", "home-sense", "load-sense",
        "impact-sense", "social-sense", "terrain-sense", "method", "performance", "pose-design", "keyframing",
        "timing", "music", "speech", "contact", "joints", "natural", "style", "character", "everyday", "props", "burst", "vehicle", "kits", "multi", "together",
        "acceptance", "review", "video", "video-people", "engine", "assets", "delivery")),
)


# The recordings have licences of their own and never go into the public package. The offline package for one's own machines takes them along.
PACK = "library/real-motions.zip"


# cmd cannot work in a folder of the kind \\server\share, and the engine cannot run from there.
NETWORK = (":network\nchcp 65001 >nul\n"
           "echo 不能在网络路径里运行。请把整个文件夹复制到本机硬盘，例如 D:\\RM，再运行一次。\n"
           "echo This cannot run from a network path. Copy the whole folder to a drive of this computer, such as D:\\RM, and run this again.\n")


def launcher(arguments, check=True):
    """The text of a .cmd file beside runtime: it says what to do if the folder is not complete, or not in a place where it can work."""
    first = "runtime\\python.exe -I -X utf8 preflight.py || goto end\n" if check else ""
    return ('@echo off\ncd /d "%~dp0" 2>nul || goto network\nif not exist "runtime\\python.exe" goto unpack\n'+first+
            "runtime\\python.exe -I -X utf8 "+arguments+'\n:end\nset "RC=%errorlevel%"\npause\nexit /b %RC%\n'
            ":unpack\nchcp 65001 >nul\n"
            "echo 这里还没有运行环境。请先完整解压整个 ZIP。用公开安装包时，再运行上一级文件夹里的 Prepare.cmd 或 Install.cmd。\n"
            "echo The runtime is not here yet. Extract the whole ZIP first. With the public package, then run Prepare.cmd or Install.cmd in the folder above.\n"
            "pause\nexit /b 1\n"+NETWORK+"pause\nexit /b 1\n")


COMMANDS = {"Register": launcher("install.py register"), "Unregister": launcher("install.py unregister", check=False), "Check": launcher("install.py check"),
            "Editor": launcher("plugin.py demo")}


def version():
    """Read the engine version without importing or starting a model runtime."""
    source = Path(__file__).with_name("plugin.py").read_text("utf8")
    for item in ast.parse(source).body:
        if isinstance(item, ast.Assign) and any(getattr(name, "id", None) == "VERSION" for name in item.targets):
            return ast.literal_eval(item.value)
    raise ValueError("Missing Motion version")
