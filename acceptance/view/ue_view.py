# Renders an imported AnimSequence on the target mannequin inside Unreal Engine, frame by frame.
import json, os, sys, unreal
S = json.load(open(os.environ["RUYI_VIEW"], encoding="utf8"))
out = S["out"]; os.makedirs(out, exist_ok=True)
log = open(out + "/../" + S["name"] + ".log", "w")
def say(*a): print(*a, file=log, flush=True)
try:
    L = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem); E = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    L.new_level("/Game/RuyiView_" + S["name"])
    seq = unreal.load_asset(S["anim"]); mesh = unreal.load_asset(S["mesh"])
    # Motion is Y-up metres, +Z forward. Unreal import maps it to Z-up centimetres.
    def v(p): return unreal.Vector(*[sum(a * b for a, b in zip(r, p)) * 100 for r in S["basis"]])
    def spawn(kind, loc, rot=unreal.Rotator(0, 0, 0)): return E.spawn_actor_from_class(kind, loc, rot)
    cube = unreal.load_asset("/Engine/BasicShapes/Cube")
    lib = unreal.MaterialEditingLibrary
    def paint(hexa):
        path = "/Game/M_" + hexa.strip("#")
        if unreal.EditorAssetLibrary.does_asset_exist(path): return unreal.load_asset(path)
        m = unreal.AssetToolsHelpers.get_asset_tools().create_asset("M_" + hexa.strip("#"), "/Game", unreal.Material, unreal.MaterialFactoryNew())
        n = lib.create_material_expression(m, unreal.MaterialExpressionConstant3Vector)
        c = [(int(hexa[i:i+2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
        n.set_editor_property("constant", unreal.LinearColor(*c, 1)); lib.connect_material_property(n, "", unreal.MaterialProperty.MP_BASE_COLOR); lib.recompile_material(m); return m
    def box(lo, hi, color):
        a, b = v(lo), v(hi); d = b - a
        act = spawn(unreal.StaticMeshActor, (a + b) * .5); act.static_mesh_component.set_static_mesh(cube)
        act.set_actor_scale3d(unreal.Vector(*(max(abs(x), .1) / 100 for x in (d.x, d.y, d.z)))); act.static_mesh_component.set_material(0, paint(color)); return act
    box([-8, -.05, -8], [8, 0, 8], "#33414f")
    for k in range(-8, 9): box([k-.01, 0, -8], [k+.01, .002, 8], "#516273"); box([-8, 0, k-.01], [8, .002, k+.01], "#516273")
    for b in S.get("boxes", []):
        if not b.get("skip_ue"): box(b["min"], b["max"], b["color"])
    doors = []
    for d in S.get("doors", []):
        for b in d["boxes"]:
            a = box(b["min"], b["max"], b["color"]); a.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            doors.append((a, v(d["origin"]), a.get_actor_location() - v(d["origin"]), d["degrees"]))
    movers = []
    for d in S.get("movers", []):
        for b in d["boxes"]:
            a = box(b["min"], b["max"], b["color"]); a.static_mesh_component.set_mobility(unreal.ComponentMobility.MOVABLE)
            movers.append((a, a.get_actor_location(), d["path"]))
    def swing(f):
        for a, r, path in movers:
            x, y, z, i, j, k, w = path[min(f, len(path) - 1)]; rot = unreal.Quat(-i, -k, -j, w).rotator()  # the basis swaps two axes
            a.set_actor_location_and_rotation(v([x, y, z]) + unreal.MathLibrary.greater_greater_vector_rotator(r, rot), rot, False, False)
        for a, o, r, deg in doors:
            rot = unreal.Rotator(0, 0, -deg[min(f, len(deg) - 1)])  # Y-up right-handed to Unreal yaw
            a.set_actor_location_and_rotation(o + unreal.MathLibrary.greater_greater_vector_rotator(r, rot), rot, False, False)
    sun = spawn(unreal.DirectionalLight, unreal.Vector(0, 0, 500), unreal.Rotator(0, -50, 35)); sun.light_component.set_intensity(2.2)
    fill = spawn(unreal.DirectionalLight, unreal.Vector(0, 0, 500), unreal.Rotator(0, -35, 215)); fill.light_component.set_intensity(1.3); fill.light_component.set_cast_shadows(False)
    sky = spawn(unreal.SkyLight, unreal.Vector(0, 0, 300)); sky.light_component.set_intensity(.5)
    # A dim lamp at the camera. Without it a limb that points away from the sun is black.
    lamp = spawn(unreal.DirectionalLight, unreal.Vector(0, 0, 500)); lamp.light_component.set_mobility(unreal.ComponentMobility.MOVABLE); lamp.light_component.set_intensity(.5); lamp.light_component.set_cast_shadows(False)
    man = spawn(unreal.SkeletalMeshActor, v([S["actor"][0], 0, S["actor"][1]]) if "actor" in S else unreal.Vector(0, 0, 0)); c = man.skeletal_mesh_component
    c.set_skinned_asset_and_update(mesh); c.set_update_animation_in_editor(True); c.set_editor_property("visibility_based_anim_tick_option", unreal.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
    seq.set_editor_property("enable_root_motion", False)  # view copy only
    at = unreal.AssetToolsHelpers.get_asset_tools()
    if unreal.EditorAssetLibrary.does_asset_exist("/Game/Seq_" + S["name"]): unreal.EditorAssetLibrary.delete_asset("/Game/Seq_" + S["name"])
    ls = at.create_asset("Seq_" + S["name"], "/Game", unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
    ls.set_display_rate(unreal.FrameRate(30, 1)); ls.set_playback_start(0); ls.set_playback_end(2000)
    track = ls.add_possessable(man).add_track(unreal.MovieSceneSkeletalAnimationTrack); sec = track.add_section(); sec.set_range(0, 2000)
    par = sec.get_editor_property("params"); par.set_editor_property("animation", seq); sec.set_editor_property("params", par)
    SL = unreal.LevelSequenceEditorBlueprintLibrary; SL.open_level_sequence(ls)
    rt = unreal.RenderingLibrary.create_render_target2d(unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world(), *S.get("size", (960, 720)), unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
    cam = spawn(unreal.SceneCapture2D, unreal.Vector(0, 0, 0)); cc = cam.capture_component2d
    cc.texture_target = rt; cc.capture_source = unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR; cc.fov_angle = S.get("hfov", 54); cc.capture_every_frame = False
    pp = cc.post_process_settings
    for k, x in dict(auto_exposure_method=unreal.AutoExposureMethod.AEM_MANUAL, auto_exposure_bias=S.get("exposure", 0.0), auto_exposure_apply_physical_camera_exposure=False).items(): pp.set_editor_property("override_" + k, True); pp.set_editor_property(k, x)
    cc.post_process_settings = pp; cc.post_process_blend_weight = 1; cc.capture_on_movement = False
    frames = seq.get_editor_property("number_of_sampled_keys") if hasattr(seq, "number_of_sampled_keys") else round(seq.get_play_length() * 30) + 1
    say("frames", frames, "length", seq.get_play_length(), "root motion", seq.get_editor_property("enable_root_motion"))
    for bone in ("root", "pelvis", "foot_l", "head"): say(bone, c.get_socket_location(bone))
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    state = dict(i=-30, n=0)
    def tick(dt):
        try:
            i = state["i"]; f = max(0, i)
            if i >= frames * 2:
                say("done", state["n"]); unreal.unregister_slate_post_tick_callback(h); unreal.SystemLibrary.quit_editor(); return
            f = f // 2
            SL.set_current_time(f); SL.force_update(); swing(f)
            p = c.get_socket_location("pelvis")
            t = v(S["target"]) if "target" in S else unreal.Vector(p.x, p.y, 85)
            o = v(S["camera"]); e = t + o
            for view in S.get("views", []):
                if view["frame"] <= f: S.update({k: view[k] for k in ("eye", "look", "roll", "hfov")})
            cc.set_editor_property("fov_angle", S.get("hfov", 54))
            if "eye" in S: e, t = v(S["eye"]), v(S["look"])
            look = unreal.MathLibrary.find_look_at_rotation(e, t); look.roll = -S.get("roll", 0.0)
            cam.set_actor_location_and_rotation(e, look, False, False); lamp.set_actor_rotation(look, False)
            if i >= 0 and i % 2:
                cc.capture_scene(); unreal.RenderingLibrary.export_render_target(world, rt, out, "f%05d.png" % f); state["n"] += 1
                if f % 30 == 0: say(f, "pelvis", c.get_socket_location("pelvis"), "hand_r", c.get_socket_location("hand_r"))
            state["i"] += 1
        except Exception as x: say("ERR", repr(x)); unreal.unregister_slate_post_tick_callback(h); unreal.SystemLibrary.quit_editor()
    h = unreal.register_slate_post_tick_callback(tick)
except Exception as x:
    import traceback; say("ERR", traceback.format_exc()); unreal.SystemLibrary.quit_editor()
