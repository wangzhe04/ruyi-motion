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


# The skin in the rest pose: one point of each small cube, with its way out and the bones that carry it.
# The worker picks the trunk, the hands and the forearms from it, because only it knows which bone is which.
func skin_points(character: Node3D, bones: Skeleton3D) -> Array:
	var low := INF
	var high := -INF
	for i in bones.get_bone_count():
		var at := bones.get_bone_global_rest(i).origin
		for v in [at.x, at.y, at.z]:
			low = minf(low, v)
			high = maxf(high, v)
	var step := (high - low) / 170.0
	var cells := {}
	var points: Array = []
	if not is_finite(step) or step <= 0.0:
		return points
	for child in character.find_children("*", "MeshInstance3D", true, false):
		var instance := child as MeshInstance3D
		if not instance.mesh or not instance.skin or instance.get_node_or_null(instance.skeleton) != bones:
			continue
		var skin := instance.skin
		var joints: Array[int] = []
		var binds: Array[Transform3D] = []
		for bind in skin.get_bind_count():
			var name := String(skin.get_bind_name(bind))
			joints.append(bones.find_bone(name) if name != "" else skin.get_bind_bone(bind))
			if joints[bind] < 0 or joints[bind] >= bones.get_bone_count():
				binds.append(Transform3D.IDENTITY)  # No vertex hangs on it, or skinned_meshes had refused the character.
				continue
			binds.append(bones.get_bone_global_rest(joints[bind]) * skin.get_bind_pose(bind))
		for surface in instance.mesh.get_surface_count():
			var arrays := instance.mesh.surface_get_arrays(surface)
			if arrays.size() <= Mesh.ARRAY_WEIGHTS or arrays[Mesh.ARRAY_WEIGHTS] == null or arrays[Mesh.ARRAY_NORMAL] == null:
				continue
			var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
			var normals: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL]
			var weights: PackedFloat32Array = arrays[Mesh.ARRAY_WEIGHTS]
			var indices: PackedInt32Array = arrays[Mesh.ARRAY_BONES]
			if vertices.is_empty() or normals.size() != vertices.size():
				continue
			var each := weights.size() / vertices.size()
			for v in vertices.size():
				var at := Vector3.ZERO
				var out := Vector3.ZERO
				var total := 0.0
				var shares: Array = []
				for k in range(v * each, (v + 1) * each):
					if weights[k] > 0.0:
						total += weights[k]
						at += binds[indices[k]] * vertices[v] * weights[k]
						out += binds[indices[k]].basis * normals[v] * weights[k]
						shares.append([joints[indices[k]], weights[k]])
				if total <= 0.0 or out.length_squared() <= 0.0:
					continue
				at /= total
				out = out.normalized()
				var cell := Vector3i((at / step).floor())
				if not at.is_finite() or not out.is_finite() or cells.has(cell):
					continue
				cells[cell] = true
				points.append([[at.x, at.y, at.z], [out.x, out.y, out.z], shares])
	return points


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
	# This PackedScene is intentionally outside the tree. Resolve the scene's vertical
	# in skeleton space without activating scripts or relying on global_transform.
	var at: Node = bones
	var world := Basis.IDENTITY
	while at is Node3D:
		world = at.transform.basis * world
		if at.top_level:
			break
		at = at.get_parent()
	var size := world.get_scale()
	if not world.is_finite() or world.determinant() <= 0 or not size.is_equal_approx(Vector3.ONE * size.x) or \
			not world.is_equal_approx(world.orthonormalized().scaled(size)):
		push_error("Invalid, mirrored, sheared or non-uniform skeleton space")
		character.free()
		return {}
	var up := (world.inverse() * Vector3.UP).normalized()
	var turn := world.orthonormalized().get_rotation_quaternion()
	var info := {
		"phase": "probe", "skeleton": String(character.get_path_to(bones)),
		"up": [up.x, up.y, up.z], "metresPerUnit": size.x, "turn": [turn.x, turn.y, turn.z, turn.w],
		"names": [], "parents": [], "rotations": [], "positions": [], "scales": [], "uneven": [],
		"skinnedMeshes": skinned_meshes(character, bones),
		"dependencies": dependencies(request.character),
	}
	if info.skinnedMeshes > 0:
		info["skin"] = skin_points(character, bones)
	for i in bones.get_bone_count():
		var rest := bones.get_bone_rest(i)
		var scale := rest.basis.get_scale()
		var basis := rest.basis.orthonormalized()
		# Exporters leave hair and straps a little uneven. Only bones that carry the body have to be even.
		if not rest.is_finite():
			push_error("Invalid target rest transform of " + bones.get_bone_name(i))
			character.free()
			return {}
		if rest.basis.determinant() <= 0 or scale[scale.min_axis_index()] <= 0.0 or \
				scale[scale.max_axis_index()] > 1.0002 * scale[scale.min_axis_index()] or \
				absf(rest.basis.x.normalized().dot(rest.basis.y.normalized())) > .0002 or \
				absf(rest.basis.x.normalized().dot(rest.basis.z.normalized())) > .0002 or \
				absf(rest.basis.y.normalized().dot(rest.basis.z.normalized())) > .0002:
			info.uneven.append(bones.get_bone_name(i))
			scale = Vector3.ONE * maxf(absf(scale.x), .000001)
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
	# A scene may have been saved in a pose. What nothing animates has to be as the worker knows it, at rest.
	var bones := find_bones(character)
	if bones:
		bones.reset_bone_poses()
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


func build_animation(size: float) -> Animation:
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
		# Godot multiplies the places of a track by the motion scale, which an import with a humanoid BoneMap sets to the height of the hips.
		animation.position_track_insert_key(root_track, t / 30.0, vector(motion.origin[t]) / size)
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
	# Uneven hair and straps, and what hangs on them, have no exact counterpart in the worker. Nothing animates them.
	var loose := {}
	for j in motion.get("loose", []):
		loose[int(j)] = true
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
			if loose.has(j):
				continue
			var delta := (bones.global_basis * (actual.origin - vector(expected.positions[j]))).length()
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
	var response := {"phase": request.phase, "frames": request.frames, "tracks": animation.get_track_count(),
		"posesVerified": true, "targetRig": result}
	# Return just the small set of requested positions on reload. The Python
	# worker consumes them from its temporary directory, never the journal.
	if request.phase == "reload" and request.has("comparisonBones"):
		var rows := []
		var cycle := []
		for t in int(request.frames):
			player.seek(t / 30.0, true)
			bones.force_update_all_bone_transforms()
			var row := []
			for index in request.comparisonBones:
				var point := bones.get_bone_global_pose(int(index)).origin
				if not point.is_finite():
					return {}
				row.append([point.x, point.y, point.z])
			rows.append(row)
			if request.has("cycleBones") and (t < 2 or t >= int(request.frames) - 2):
				var local := []
				for index in request.cycleBones:
					var q := bones.get_bone_pose_rotation(int(index))
					if not q.is_finite():
						return {}
					local.append([q.x, q.y, q.z, q.w])
				cycle.append(local)
		response.comparisonPoints = rows
		if request.has("cycleBones"):
			response.cyclePoints = cycle
	return response


func source_animation(clip: Dictionary) -> Animation:
	var source := load_rig("res://RuyiMotion/" + clip.asset + ".tscn")
	if not source:
		return null
	var player: AnimationPlayer = source.get_node("RuyiMotionPlayer")
	var animation := player.get_animation("RuyiMotion").duplicate(true) as Animation
	source.free()
	if animation.get_track_count() != clip.tracks or abs(animation.length * 30 - clip.frames + 1) > 0.01:
		return null
	for i in animation.get_track_count():
		if animation.track_get_key_count(i) != clip.frames:
			return null
	return animation


func append_motion(sequence: Animation, clip: Animation, size: int, overlap: int) -> bool:
	# Align heading and horizontal root at the middle of the blend, preserving vertical travel.
	var previous := sequence.track_get_key_count(0)
	var root_path := NodePath(request.skeleton + ":" + request.hipName)
	var pos := clip.find_track(root_path, Animation.TYPE_POSITION_3D)
	var rot := clip.find_track(root_path, Animation.TYPE_ROTATION_3D)
	if pos < 0 or rot < 0 or sequence.get_track_count() != clip.get_track_count():
		return false
	for i in clip.get_track_count():
		if clip.track_get_type(i) != sequence.track_get_type(i) or clip.track_get_path(i) != sequence.track_get_path(i):
			return false
	var before := mini(previous - 1, previous - overlap + (overlap >> 1))
	var after := overlap >> 1
	var q0: Quaternion = sequence.track_get_key_value(rot, before)
	var q1: Quaternion = clip.track_get_key_value(rot, after)
	var p0: Vector3 = sequence.track_get_key_value(pos, before)
	var p1: Vector3 = clip.track_get_key_value(pos, after)
	var up := vector(request.up).normalized()
	var forward := vector(request.forward).normalized()
	var left := (q0 * forward).slide(up)
	var right := (q1 * forward).slide(up)
	if minf(left.length_squared(), right.length_squared()) < 0.0001:
		push_error("Vertical hip facing at transition. Select a different boundary.")
		return false
	var yaw := Quaternion(up, right.signed_angle_to(left, up))
	var shift := (p0 - p1).slide(up)
	for track in clip.get_track_count():
		for t in size:
			var target := previous - overlap + t
			var w := 1.0
			if overlap > 1 and t < overlap:
				w = smoothstep(0.0, float(overlap - 1), float(t))
			if track == pos:
				var point: Vector3 = clip.track_get_key_value(track, t)
				point = yaw * (point - p1) + p1 + shift
				if t < overlap:
					var prev: Vector3 = sequence.track_get_key_value(track, target)
					sequence.track_set_key_value(track, target, prev.lerp(point, w))
				else:
					sequence.position_track_insert_key(track, target / 30.0, point)
			elif clip.track_get_type(track) == Animation.TYPE_ROTATION_3D:
				var value: Quaternion = clip.track_get_key_value(track, t)
				if track == rot:
					value = (yaw * value).normalized()
				if t < overlap:
					var previous_q: Quaternion = sequence.track_get_key_value(track, target)
					sequence.track_set_key_value(track, target, previous_q.slerp(value, w).normalized())
				else:
					sequence.rotation_track_insert_key(track, target / 30.0, value)
			else:
				return false
	return true


func assemble(output: String) -> Dictionary:
	var rig := new_rig()
	if not rig:
		return {}
	var player: AnimationPlayer = rig.get_node("RuyiMotionPlayer")
	var library := AnimationLibrary.new()
	var sequence: Animation
	var marks: Array = []
	for clip in request.clips:
		var anim := source_animation(clip)
		if not anim or library.add_animation(clip.name, anim) != OK:
			return {}
		if not sequence:
			sequence = anim.duplicate(true)
			sequence.length = (request.frames - 1) / 30.0
		else:
			var previous := sequence.track_get_key_count(0)
			marks.append({"name": clip.name, "startFrame": previous - int(request.blendFrames), "endFrame": previous})
			if not append_motion(sequence, anim, int(clip.frames), int(request.blendFrames)):
				return {}
	if sequence.track_get_key_count(0) != request.frames or library.add_animation("RuyiSequence", sequence) != OK:
		return {}
	rig.set_meta("ruyi_transitions", marks)
	player.add_animation_library("", library)
	player.autoplay = "RuyiSequence"
	if not save_rig(rig, output):
		return {}
	rig.free()
	return {"phase": "assemble", "frames": request.frames, "tracks": sequence.get_track_count()}


func playback(output: String) -> Dictionary:
	var rig := load_rig(output)
	if not rig:
		return {}
	root.add_child(rig)
	var character: Node3D = rig.get_node("Character")
	var bones := find_bones(character)
	if not bones:
		return {}
	var meshes := skinned_meshes(character, bones)
	var player: AnimationPlayer = rig.get_node("RuyiMotionPlayer")
	var sequence := player.get_animation("RuyiSequence")
	if not sequence or player.autoplay != "RuyiSequence" or meshes != request.skinnedMeshes or \
			abs(sequence.length * 30 - request.frames + 1) > 0.01:
		return {}
	for track in sequence.get_track_count():
		if sequence.track_get_key_count(track) != request.frames:
			return {}
	var names: Array = []
	# Exercise named actions on the same loaded character before evaluating the baked sequence.
	for clip in request.clips:
		var named := player.get_animation(clip.name)
		if not named or named.get_track_count() != clip.tracks or abs(named.length * 30 - clip.frames + 1) > 0.01:
			return {}
		player.play(clip.name, request.blendFrames / 30.0)
		var last := int(clip.frames) - 2
		var blend := mini(last, int(request.blendFrames))
		for t in blend + 1:
			player.advance(0.0 if t == 0 else 1.0 / 30.0)
			bones.force_update_all_bone_transforms()
			if player.current_animation != clip.name or not bones.get_bone_global_pose(request.hip).is_finite():
				return {}
		player.advance((last - blend) / 30.0)
		if abs(player.current_animation_position * 30.0 - last) > 0.1:
			return {}
		names.append(clip.name)
	player.stop()
	player.play("RuyiSequence", 0.0)
	var step_peak := 0.0
	var angle_peak := 0.0
	var step_frame := 0
	var angle_frame := 0
	var previous := Vector3.ZERO
	var previous_rotations: Array[Quaternion] = []
	previous_rotations.resize(bones.get_bone_count())
	var marks: Array = rig.get_meta("ruyi_transitions")
	if marks.size() != request.clips.size() - 1:
		return {}
	for i in marks.size():
		var marker: Dictionary = marks[i]
		if marker.name != request.clips[i + 1].name:
			return {}
		marker["maxRootStepMetres"] = 0.0
		marker["peakRotationDegrees"] = 0.0
	for t in int(request.frames):
		player.advance(0.0 if t == 0 else 1.0 / 30.0)
		if abs(player.current_animation_position * 30.0 - t) > 0.1:
			return {}
		bones.force_update_all_bone_transforms()
		var point := bones.to_global(bones.get_bone_global_pose(request.hip).origin)
		var step := 0.0 if t == 0 else previous.distance_to(point)
		var angle := 0.0
		for j in bones.get_bone_count():
			if not bones.get_bone_global_pose(j).is_finite():
				return {}
			var q := bones.get_bone_pose_rotation(j)
			if t > 0:
				angle = maxf(angle, rad_to_deg(q.angle_to(previous_rotations[j])))
			previous_rotations[j] = q
		if step > step_peak:
			step_peak = step
			step_frame = t
		if angle > angle_peak:
			angle_peak = angle
			angle_frame = t
		for marker in marks:
			if t >= marker.startFrame and t <= marker.endFrame:
				marker.maxRootStepMetres = maxf(marker.maxRootStepMetres, step)
				marker.peakRotationDegrees = maxf(marker.peakRotationDegrees, angle)
		previous = point
	return {"phase": "playback", "names": names, "framesChecked": int(request.frames), "skinnedMeshes": meshes,
		"maxRootStepMetres": step_peak, "rootPeakFrame": step_frame, "peakRotationDegrees": angle_peak,
		"rotationPeakFrame": angle_frame, "transitions": marks.size(), "seams": marks}


func run() -> Dictionary:
	request = read_json("input.json")
	if request.phase == "probe":
		return probe()
	var output: String = "res://RuyiMotion/" + request.asset + ".tscn"
	if request.phase == "assemble":
		return assemble(output)
	if request.phase == "playback":
		return playback(output)
	var rig: Node3D
	motion = read_json("retarget.json")
	if request.phase == "create":
		rig = new_rig()
		if not rig:
			return {}
		var library := AnimationLibrary.new()
		var bones := find_bones(rig.get_node("Character"))
		if not bones or bones.motion_scale <= 0.0:
			return {}
		library.add_animation("RuyiMotion", build_animation(bones.motion_scale))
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
