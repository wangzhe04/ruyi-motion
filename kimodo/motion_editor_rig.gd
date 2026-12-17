# Granted Godot humanoid. The original PackedScene and its resources stay untouched.
extends SceneTree

var directory := OS.get_environment("RUYI_EDITOR_REQUEST").get_base_dir()
var request: Dictionary
var motion: Dictionary


func read_json(name: String) -> Dictionary:
	return JSON.parse_string(FileAccess.get_file_as_string(directory.path_join(name)))


func vector(v: Array) -> Vector3:
	return Vector3(v[0], v[1], v[2])


func rotation(q: Array) -> Quaternion:
	return Quaternion(q[0], q[1], q[2], q[3]).normalized()


func character_scene() -> Node3D:
	var packed := ResourceLoader.load(request.character, "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
	if packed:
		return packed.instantiate() as Node3D
	return null


func find_bones(character: Node3D) -> Skeleton3D:
	if request.skeleton != "":
		return character.get_node_or_null(request.skeleton) as Skeleton3D
	var candidates := character.find_children("*", "Skeleton3D", true, false)
	if character is Skeleton3D:
		candidates.append(character)
	if candidates.size() != 1:
		push_error("Choose one target skeleton with --skeleton")
		return null
	return candidates[0] as Skeleton3D


func skinned_meshes(character: Node3D, bones: Skeleton3D) -> int:
	var count := 0
	for child in character.find_children("*", "MeshInstance3D", true, false):
		var instance := child as MeshInstance3D
		if not instance.mesh or not instance.skin or instance.get_node_or_null(instance.skeleton) != bones:
			continue
		var skin := instance.skin
		var weighted := false
		for surface in instance.mesh.get_surface_count():
			var arrays := instance.mesh.surface_get_arrays(surface)
			if arrays.size() <= Mesh.ARRAY_WEIGHTS or arrays[Mesh.ARRAY_WEIGHTS] == null:
				continue
			var weights: PackedFloat32Array = arrays[Mesh.ARRAY_WEIGHTS]
			var indices: PackedInt32Array = arrays[Mesh.ARRAY_BONES]
			if weights.size() != indices.size():
				return -1
			for i in weights.size():
				if weights[i] <= 0.0:
					continue
				var bind := indices[i]
				if bind < 0 or bind >= skin.get_bind_count():
					return -1
				var name := String(skin.get_bind_name(bind))
				var joint := bones.find_bone(name) if name != "" else skin.get_bind_bone(bind)
				if joint < 0 or joint >= bones.get_bone_count():
					return -1
				weighted = true
		if weighted:
			count += 1
	return count


func dependencies(path: String) -> Array:
	var pending := [path]
	var seen := {path: true}
	var paths: Array = []
	while not pending.is_empty():
		var current: String = pending.pop_back()
		for dep in ResourceLoader.get_dependencies(current):
			var parts := dep.split("::")
			var file := parts[parts.size() - 1]
			if parts[0].begins_with("uid://"):
				var uid := ResourceUID.text_to_id(parts[0])
				if ResourceUID.has_id(uid):
					file = ResourceUID.get_id_path(uid)
			if not seen.has(file):
				seen[file] = true
				pending.append(file)
				paths.append(file)
	return paths


func probe() -> Dictionary:
	var character := character_scene()
	if not character:
		return {}
	var bones := find_bones(character)
	if not bones:
		character.free()
		return {}
	var info := {
		"phase": "probe", "skeleton": String(character.get_path_to(bones)),
		"names": [], "parents": [], "rotations": [], "positions": [], "scales": [],
		"skinnedMeshes": skinned_meshes(character, bones),
		"dependencies": dependencies(request.character),
	}
	for i in bones.get_bone_count():
		var rest := bones.get_bone_rest(i)
		var scale := rest.basis.get_scale()
		var basis := rest.basis.orthonormalized()
		if not rest.is_finite() or rest.basis.determinant() <= 0 or scale.x <= 0.0 or \
				not scale.is_equal_approx(Vector3.ONE * scale.x) or \
				not rest.basis.is_equal_approx(basis.scaled(scale)):
			push_error("Invalid, mirrored, sheared or non-uniform target rest transform")
			character.free()
			return {}
		var q := basis.get_rotation_quaternion()
		info.names.append(bones.get_bone_name(i))
		info.parents.append(bones.get_bone_parent(i))
		info.rotations.append([q.x, q.y, q.z, q.w])
		info.positions.append([rest.origin.x, rest.origin.y, rest.origin.z])
		info.scales.append(scale.x)
	character.free()
	return info


func new_rig() -> Node3D:
	var character := character_scene()
	if not character:
		return null
	var rig := Node3D.new()
	rig.name = request.asset
	character.name = "Character"
	rig.add_child(character)
	character.owner = rig
	var player := AnimationPlayer.new()
	player.name = "RuyiMotionPlayer"
	rig.add_child(player)
	player.owner = rig
	player.root_node = NodePath("../Character")
	return rig


func save_rig(rig: Node3D, output: String) -> bool:
	var scene := PackedScene.new()
	return not FileAccess.file_exists(output) and scene.pack(rig) == OK and ResourceSaver.save(scene, output) == OK


func load_rig(path: String) -> Node3D:
	var scene := ResourceLoader.load(path, "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
	return scene.instantiate() as Node3D if scene else null


func build_animation() -> Animation:
	var animation := Animation.new()
	animation.length = (request.frames - 1) / 30.0
	animation.step = 1.0 / 30.0
	for item in motion.tracks:
		var bone: String = motion.names[int(item.index)]
		var track := animation.add_track(Animation.TYPE_ROTATION_3D)
		animation.track_set_path(track, NodePath(request.skeleton + ":" + bone))
		for t in int(request.frames):
			animation.rotation_track_insert_key(track, t / 30.0, rotation(item.rotations[t]))
	var root_track := animation.add_track(Animation.TYPE_POSITION_3D)
	animation.track_set_path(root_track, NodePath(request.skeleton + ":" + motion.names[int(motion.root)]))
	for t in int(request.frames):
		animation.position_track_insert_key(root_track, t / 30.0, vector(motion.origin[t]))
	return animation


func verify(rig: Node3D) -> Dictionary:
	var character: Node3D = rig.get_node("Character")
	var bones := find_bones(character)
	var player: AnimationPlayer = rig.get_node("RuyiMotionPlayer")
	var animation := player.get_animation("RuyiMotion")
	if not bones or not animation or bones.get_bone_count() != motion.names.size() or \
			animation.get_track_count() != motion.tracks.size() + 1 or \
			abs(animation.length * 30 - request.frames + 1) > 0.01:
		return {}
	var meshes := skinned_meshes(character, bones)
	if meshes < 1 or meshes != motion.targetRig.skinnedMeshes:
		return {}
	for i in bones.get_bone_count():
		if bones.get_bone_name(i) != motion.names[i] or bones.get_bone_parent(i) != motion.parents[i]:
			return {}
	for track in animation.get_track_count():
		if animation.track_get_key_count(track) != request.frames:
			return {}
	var position_error := 0.0
	var rotation_error := 0.0
	player.play("RuyiMotion")
	for k in request.samples.size():
		player.seek(request.samples[k] / 30.0, true)
		bones.force_update_all_bone_transforms()
		var expected: Dictionary = motion.expected[k]
		for j in bones.get_bone_count():
			var actual := bones.get_bone_global_pose(j)
			if not actual.is_finite():
				return {}
			var delta := actual.origin.distance_to(vector(expected.positions[j]))
			var q := actual.basis.orthonormalized().get_rotation_quaternion()
			var angle := rad_to_deg(q.angle_to(rotation(expected.rotations[j])))
			if not is_finite(angle) or delta > 0.002 or angle > 0.25:
				push_error("Retarget mismatch frame %d, joint %d: %.6fm, %.6fdeg" % [request.samples[k], j, delta, angle])
				return {}
			position_error = maxf(position_error, delta)
			rotation_error = maxf(rotation_error, angle)
	var result: Dictionary = motion.targetRig
	result["maxPositionErrorMetres"] = position_error
	result["maxRotationErrorDegrees"] = rotation_error
	return {"phase": request.phase, "frames": request.frames, "tracks": animation.get_track_count(),
		"posesVerified": true, "targetRig": result}


func run() -> Dictionary:
	request = read_json("input.json")
	if request.phase == "probe":
		return probe()
	var output: String = "res://RuyiMotion/" + request.asset + ".tscn"
	var rig: Node3D
	motion = read_json("retarget.json")
	if request.phase == "create":
		rig = new_rig()
		if not rig:
			return {}
		var library := AnimationLibrary.new()
		library.add_animation("RuyiMotion", build_animation())
		rig.get_node("RuyiMotionPlayer").add_animation_library("", library)
		if not save_rig(rig, output):
			return {}
	else:
		rig = load_rig(output)
	if not rig:
		return {}
	root.add_child(rig)
	return verify(rig)


func _initialize() -> void:
	execute.call_deferred()


func execute() -> void:
	quit(1)
	var result := run()
	if not result.is_empty():
		var path := directory.path_join(request.phase + ".json")
		var report := FileAccess.open(path, FileAccess.WRITE)
		report.store_string(JSON.stringify(result, "", true, true))
		report.close()
		quit(0)
