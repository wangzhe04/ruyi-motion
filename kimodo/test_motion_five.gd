extends SceneTree

# Read the animation tracks back from independently saved native scenes.
const ACTIONS := ["Idle", "Walk", "Run", "Stop", "Turn", "RuyiSequence"]


func describe(clip: Animation) -> Dictionary:
	var digest := HashingContext.new()
	if digest.start(HashingContext.HASH_SHA256) != OK or clip.get_track_count() != 22:
		return {}
	# Godot 4.5 stores lengths in single precision, 4.7 in double. Keep the
	# original engine precision for that metadata field on both readers.
	var duration := PackedFloat32Array([clip.length])[0]
	digest.update(var_to_bytes([duration, clip.loop_mode, clip.get_track_count()]))
	var angle := 0.0
	var travel := Vector3.ZERO
	var frames := roundi(clip.length * 30) + 1
	for track in clip.get_track_count():
		var kind := clip.track_get_type(track)
		if clip.track_get_key_count(track) != frames or frames < 2:
			return {}
		# NodePath serialization can include unstable padding. Its string is canonical.
		digest.update(var_to_bytes([kind, str(clip.track_get_path(track)), clip.track_get_interpolation_type(track),
				clip.track_is_enabled(track), frames]))
		for key in frames:
			var at := clip.track_get_key_time(track, key)
			if absf(at * 30 - key) > 0.01:
				return {}
			digest.update(var_to_bytes([at, clip.track_get_key_transition(track, key),
					clip.track_get_key_value(track, key)]))
		if kind == Animation.TYPE_ROTATION_3D and track < 21:
			var a: Quaternion = clip.track_get_key_value(track, 0)
			var b: Quaternion = clip.track_get_key_value(track, frames - 1)
			angle = maxf(angle, rad_to_deg(a.normalized().angle_to(b.normalized())))
		elif kind == Animation.TYPE_POSITION_3D and track == 21:
			travel = clip.track_get_key_value(track, frames - 1) - clip.track_get_key_value(track, 0)
		else:
			return {}
	return {"sha256": digest.finish().hex_encode(), "frames": frames, "rotationGapDegrees": angle,
			"verticalGapMetres": absf(travel.y), "travelMetres": Vector2(travel.x, travel.z).length()}


func read_library(scene: String) -> Dictionary:
	if not scene.begins_with("res://RuyiMotion/RuyiSet_") or not scene.ends_with(".tscn"):
		return {}
	var rig := load(scene).instantiate() as Node3D
	var player := rig.get_node("RuyiMotionPlayer") as AnimationPlayer
	var report := {}
	if player.autoplay == "RuyiSequence" and player.get_animation_list().size() == ACTIONS.size():
		for action in ACTIONS:
			if not player.has_animation(action):
				break
			var data := describe(player.get_animation(action))
			if data.is_empty():
				break
			report[action] = data
	rig.free()
	return report


func _initialize() -> void:
	quit(1)
	var paths := OS.get_cmdline_user_args()
	if paths.size() != 2:
		return
	var original := read_library(paths[0])
	var edited := read_library(paths[1])
	if original.size() != ACTIONS.size() or edited.size() != ACTIONS.size():
		push_error("Expected a named 21-joint motion library and its edited copy")
		return
	for action in ACTIONS:
		var changed: bool = original[action].sha256 != edited[action].sha256
		if changed != (action in ["Walk", "RuyiSequence"]):
			push_error("Unexpected track digest change for ", action)
			return
	if edited.Walk.rotationGapDegrees > 0.2 or edited.Walk.verticalGapMetres > 0.002 or \
			edited.Walk.travelMetres < 0.1:
		push_error("Target-rig Walk closure failed ", edited.Walk)
		return
	var out := FileAccess.open("res://readback.json", FileAccess.WRITE)
	if not out:
		return
	out.store_string(JSON.stringify({"before": original, "after": edited}, "\t"))
	out.close()
	print("Native animation hashes verified. Walk closure ", edited.Walk)
	quit(0)
