extends "res://test_motion_patch.gd"

# Native readback is specific to test_motion_editor_character.gd. Its foot shells
# are rigidly skinned to the ankle bone. Measure the actual stored surface vertices
# and the speed of the SAME material point at the next frame.
const FEET := ["LeftFoot", "RightFoot"]


func foot_vertices(mesh: MeshInstance3D, bones: Skeleton3D, joint: int) -> PackedVector3Array:
	var result := PackedVector3Array()
	for surface in mesh.mesh.get_surface_count():
		var arrays := mesh.mesh.surface_get_arrays(surface)
		var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
		var joints: PackedInt32Array = arrays[Mesh.ARRAY_BONES]
		var weights: PackedFloat32Array = arrays[Mesh.ARRAY_WEIGHTS]
		if joints.size() != 4 * vertices.size() or weights.size() != joints.size():
			return PackedVector3Array()
		for i in vertices.size():
			var bind := joints[4*i]
			if bind < 0 or bind >= mesh.skin.get_bind_count() or weights[4*i] != 1. \
					or weights[4*i+1] != 0. or weights[4*i+2] != 0. or weights[4*i+3] != 0.:
				return PackedVector3Array()
			if mesh.skin.get_bind_bone(bind) == joint:
				if not (bones.get_bone_global_rest(joint) * mesh.skin.get_bind_pose(bind)).is_equal_approx(Transform3D.IDENTITY):
					return PackedVector3Array()
				result.append(mesh.skin.get_bind_pose(bind) * vertices[i])
	return result


func lowest(vertices: PackedVector3Array, pose: Transform3D) -> int:
	var best := 0
	var height := INF
	var world := pose * vertices
	for i in world.size():
		if world[i].y < height:
			height = world[i].y
			best = i
	return best


func read_clip(actor: Node3D, spec: Dictionary) -> Dictionary:
	var clip := super.read_clip(actor, spec)
	if clip.is_empty():
		return {}
	var bones := actor.get_node("Character/Body/CharacterRig") as Skeleton3D
	var mesh := bones.get_node("OriginalMesh") as MeshInstance3D
	var player := actor.get_node("RuyiMotionPlayer") as AnimationPlayer
	if mesh.skin == null or mesh.get_node_or_null(mesh.skeleton) != bones or \
			not mesh.transform.is_equal_approx(Transform3D.IDENTITY):
		return {}
	var animation := player.get_animation("RuyiMotion")
	var positions := []
	var meta := PackedByteArray()
	for track in animation.get_track_count():
		if animation.track_get_type(track) == Animation.TYPE_POSITION_3D:
			for f in int(spec.frames):
				var point: Vector3 = animation.track_get_key_value(track, f)
				positions.append(xyz(point))
				meta.append_array(var_to_bytes([animation.track_get_key_time(track,f), point.x, point.z,
						animation.track_get_key_transition(track,f)]))
	clip.rootPositions = positions
	clip.rootWithoutY = digest(meta)
	var foot_ids := []
	var local := []
	var rest := {}
	for name in FEET:
		var id := bones.find_bone(name)
		var points := foot_vertices(mesh, bones, id)
		if points.is_empty():
			return {}
		var neutral := bones.global_transform * bones.get_bone_global_rest(id)
		var minimum := neutral * points[lowest(points, neutral)]
		rest[name] = {"vertices": points.size(), "lowestY": minimum.y}
		foot_ids.append(id)
		local.append(points)
	var prior := []
	var material := []
	var foot := []
	var count := int(spec.frames)
	player.stop()
	player.play("RuyiMotion")
	player.advance(0.)
	for f in count:
		if absf(player.current_animation_position * FPS - f) > .001:
			return {}
		bones.force_update_all_bone_transforms()
		var row := []
		for j in 2:
			var pose := bones.global_transform * bones.get_bone_global_pose(foot_ids[j])
			var xyz0: Array = clip.samples[f].points[clip.names.find(FEET[j])]
			if pose.origin.distance_to(Vector3(xyz0[0], xyz0[1], xyz0[2])) > .000001:
				return {}
			var points: PackedVector3Array = local[j]
			var point := points[lowest(points, pose)]
			var world := pose * point
			if f == 0:
				prior.append(world)
				material.append(point)
			else:
				var next: Vector3 = pose * material[j]
				foot[f-1][j].speed = next.distance_to(prior[j]) * FPS
				material[j] = point
				prior[j] = world
			row.append({"lowestY": world.y})
		foot.append(row)
		if f+1 < count:
			player.advance(1. / FPS)
	clip.footMesh = {"rest": rest, "samples": foot}
	return clip
