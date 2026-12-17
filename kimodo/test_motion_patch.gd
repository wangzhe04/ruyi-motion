extends SceneTree

# Exercise the authored tracks and actual playback independently. The palm marker
# is the centre of the right hand shell in test_motion_editor_character.gd.
const FPS := 30.
const PALM := Vector3(-0.053, 0., 0.)


func _initialize() -> void:
	check.call_deferred()


func xyz(v: Vector3) -> Array:
	return [v.x, v.y, v.z]


func digest(data: PackedByteArray) -> String:
	var hasher := HashingContext.new()
	hasher.start(HashingContext.HASH_SHA256)
	hasher.update(data)
	return hasher.finish().hex_encode()


func read_clip(actor: Node3D, spec: Dictionary) -> Dictionary:
	var bones := actor.get_node("Character/Body/CharacterRig") as Skeleton3D
	var mesh := bones.get_node("OriginalMesh") as MeshInstance3D
	if mesh.skin == null or mesh.get_node_or_null(mesh.skeleton) != bones or mesh.get_skin_reference() == null:
		push_error("Walker skin is not bound to CharacterRig in this Godot build")
		return {}
	var player := actor.get_node("RuyiMotionPlayer") as AnimationPlayer
	var anim := player.get_animation("RuyiMotion")
	var count := int(spec.frames)
	if not anim or anim.get_track_count() != 22 or absf(anim.length * FPS - count + 1) > .001:
		return {}
	var names := []
	var ids := []
	var channels := {}
	var detailed := bool(spec.get("details", false))
	for track in anim.get_track_count():
		var name := String(anim.track_get_path(track).get_subname(0))
		var index := bones.find_bone(name)
		if index < 0 or anim.track_get_key_count(track) != count:
			return {}
		var key := name
		if anim.track_get_type(track) == Animation.TYPE_ROTATION_3D:
			ids.append(index)
			names.append(name)
		elif anim.track_get_type(track) == Animation.TYPE_POSITION_3D and name == "Hips":
			key = "RootPosition"
		else:
			return {}
		if channels.has(key):
			return {}
		var all_keys := PackedByteArray()
		var frozen := PackedByteArray()
		var frame_hashes := []
		for f in count:
			var time := anim.track_get_key_time(track, f)
			if absf(time * FPS - f) > .001:
				return {}
			var data := var_to_bytes([time, anim.track_get_key_value(track, f), anim.track_get_key_transition(track, f)])
			all_keys.append_array(data)
			if detailed:
				frame_hashes.append(digest(data))
			if f <= int(spec.startFrame) or f >= int(spec.endFrame) - 1:
				frozen.append_array(data)
		channels[key] = {"all": digest(all_keys), "protected": digest(frozen),
				"interpolation": anim.track_get_interpolation_type(track)}
		if detailed:
			channels[key].frameHashes = frame_hashes
	var wrist := bones.find_bone("RightHand")
	if names.size() != 21 or wrist < 0:
		return {}
	var samples := []
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	player.play("RuyiMotion")
	player.advance(0.)
	for f in count:
		if absf(player.current_animation_position * FPS - f) > .001:
			push_error("Wrong time at frame ", f)
			return {}
		bones.force_update_all_bone_transforms()
		var positions := []
		var rotations := []
		var global_arm := {}
		for id in ids:
			var q := bones.get_bone_pose_rotation(id)
			rotations.append([q.x, q.y, q.z, q.w])
			positions.append(xyz(bones.to_global(bones.get_bone_global_pose(id).origin)))
			if detailed:
				var name := String(bones.get_bone_name(id))
				if name in ["RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"]:
					var orientation := (bones.global_basis * bones.get_bone_global_pose(id).basis).get_rotation_quaternion()
					global_arm[name] = [orientation.x, orientation.y, orientation.z, orientation.w]
		var palm := bones.to_global(bones.get_bone_global_pose(wrist) * PALM)
		positions.append(xyz(palm))
		samples.append({"points": positions, "rotations": rotations})
		if detailed:
			samples[-1].armWorld = global_arm
		if f + 1 < count:
			player.advance(1. / FPS)
	return {"channels": channels, "names": names, "samples": samples}


func check() -> void:
	quit(1)
	var spec: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://patch.json"))
	var report := {"engine": Engine.get_version_info().string}
	var names := ["Original", "Patched"]
	if spec.sha256.has("Adjusted"):
		names.append("Adjusted")
	for name in names:
		var file: String = "res://" + name + ".tscn"
		if FileAccess.get_sha256(file) != spec.sha256[name]:
			push_error("Changed native scene ", name)
			return
		var actor := load(file).instantiate() as Node3D
		root.add_child(actor)
		var clip := read_clip(actor, spec)
		actor.free()
		if clip.is_empty():
			push_error("Failed native patch playback ", name)
			return
		report[name] = clip
	var output := FileAccess.open("res://trace.json", FileAccess.WRITE)
	if output == null:
		return
	output.store_string(JSON.stringify(report, "", true, true))
	output.close()
	print("Native patch trace ", int(spec.frames), " frames on ", names.size(), " clips")
	quit(0)
