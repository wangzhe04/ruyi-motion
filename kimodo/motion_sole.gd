extends "res://test_motion_retime.gd"

# This helper only runs in the CLI's new, disposable Walker project.
const LEG_JOINTS := ["LeftUpperLeg","LeftLowerLeg","LeftFoot","RightUpperLeg","RightLowerLeg","RightFoot"]


func record(actor: Node3D, spec: Dictionary) -> Dictionary:
	var clip := read_clip(actor, spec)
	if clip.is_empty():
		return {}
	var bones := actor.get_node("Character/Body/CharacterRig") as Skeleton3D
	var mesh := bones.get_node("OriginalMesh") as MeshInstance3D
	var player := actor.get_node("RuyiMotionPlayer") as AnimationPlayer
	var groups := {}
	for id in bones.get_bone_count():
		# The base reader checks one full-weight bind per vertex.
		var points := foot_vertices(mesh, bones, id)
		if not points.is_empty():
			groups[id] = points
	var vertices := []
	var ankle_ids := []
	var parents := []
	for name in FEET:
		var id := bones.find_bone(name)
		if not groups.has(id):
			return {}
		var local := []
		for p in groups[id]:
			local.append(xyz(p))
		vertices.append(local)
		ankle_ids.append(id)
		var knee := bones.get_bone_parent(id)
		var hip := bones.get_bone_parent(knee)
		var parent := bones.get_bone_parent(hip)
		if parent < 0 or String(bones.get_bone_name(parent)) != "Hips":
			return {}
		parents.append(parent)
	var captures := []
	player.stop()
	player.play("RuyiMotion")
	player.advance(0.)
	for f in int(spec.frames):
		if absf(player.current_animation_position * FPS - f) > .001:
			return {}
		bones.force_update_all_bone_transforms()
		var upper := []
		for parent in parents:
			var basis := bones.global_basis * bones.get_bone_global_pose(parent).basis
			var q := basis.get_rotation_quaternion()
			upper.append([q.x,q.y,q.z,q.w])
		var other_bottom := INF
		var top := -INF
		for id in groups:
			var pose := bones.global_transform * bones.get_bone_global_pose(id)
			var world: PackedVector3Array = pose * groups[id]
			var other: bool = not id in ankle_ids
			for p in world:
				top = maxf(top, p.y)
				if other:
					other_bottom = minf(other_bottom, p.y)
		captures.append({"parents": upper, "top": top, "otherBottom": other_bottom})
		if f+1 < int(spec.frames):
			player.advance(1. / FPS)
	clip.surface = {"local": vertices, "samples": captures}
	# Seek through the stored animation, including seven interior instants.
	# This catches quaternion interpolation below both endpoint heights.
	var sweep := []
	for k in 8*(int(spec.frames)-1)+1:
		player.seek(k / (8.*FPS), true)
		bones.force_update_all_bone_transforms()
		var row := []
		for id in ankle_ids:
			var pose := bones.global_transform * bones.get_bone_global_pose(id)
			var points: PackedVector3Array = groups[id]
			var p := pose * points[lowest(points, pose)]
			row.append(p.y)
		sweep.append(row)
	clip.surface.eighths = sweep
	clip.engine = Engine.get_version_info().string
	return clip


func write_plan(actor: Node3D, spec: Dictionary, dest: String) -> bool:
	if FileAccess.file_exists(dest):
		return false
	var player := actor.get_node("RuyiMotionPlayer") as AnimationPlayer
	var animation := player.get_animation("RuyiMotion")
	var selected := []
	var changed := 0
	for track in animation.get_track_count():
		var name := String(animation.track_get_path(track).get_subname(0))
		if not name in LEG_JOINTS:
			continue
		if selected.has(name) or animation.track_get_type(track) != Animation.TYPE_ROTATION_3D:
			return false
		if animation.track_get_key_count(track) != spec.frames:
			return false
		for item in spec.replacements[name]:
			var frame := int(item[0])
			if frame != item[0] or frame < int(spec.startFrame) or frame >= int(spec.endFrame):
				return false
			var prior: Quaternion = animation.track_get_key_value(track, frame)
			var next := Quaternion(item[1],item[2],item[3],item[4])
			if not next.is_normalized() or prior.angle_to(next)>deg_to_rad(15.):
				return false
			animation.track_set_key_value(track, frame, next if prior.dot(next)>0. else -next)
			changed += 1
		selected.append(name)
	var scene := PackedScene.new()
	return changed > 0 and selected.size() == 6 and scene.pack(actor) == OK and ResourceSaver.save(scene, dest) == OK


func check() -> void:
	quit(1)
	var spec: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://sole.json"))
	if not spec.name in ["Original", "Adjusted", "Control"] or FileAccess.get_sha256("res://Walker.tscn") != spec.walker:
		return
	var output := "res://" + String(spec.name)
	var input := "res://Original.tscn" if spec.has("replacements") else output + ".tscn"
	if FileAccess.get_sha256(input) != spec.sha256:
		return
	var actor := load(input).instantiate() as Node3D
	if spec.has("replacements"):
		var ok := write_plan(actor, spec, output + ".tscn")
		actor.free()
		if not ok:
			return
	else:
		root.add_child(actor)
		var trace := record(actor, spec)
		actor.free()
		if trace.is_empty():
			return
		var file := FileAccess.open("res://trace.json", FileAccess.WRITE)
		if not file:
			return
		file.store_string(JSON.stringify(trace, "", true, true))
		file.close()
	print("Sole review ", spec.name)
	quit(0)
