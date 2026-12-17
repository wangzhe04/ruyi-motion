extends SceneTree

# Rendered samples are [0, period). The terminal closure key is evaluated to
# measure the boundary but never displayed a second time on the next lap.
const FPS := 30.
const SAMPLES := ["Hips", "LeftFoot", "LeftToes", "RightFoot", "RightToes"]


func _initialize() -> void:
	check.call_deferred()


func coords(value: Vector3) -> Array:
	return [value.x, value.y, value.z]


func pose(bones: Skeleton3D, ids: Array, animated: Array) -> Dictionary:
	bones.force_update_all_bone_transforms()
	var points := []
	for index in ids:
		points.append(coords(bones.to_global(bones.get_bone_global_pose(index).origin)))
	var rotations := []
	for index in animated:
		var q := bones.get_bone_pose_rotation(index)
		rotations.append([q.x, q.y, q.z, q.w])
	return {"points": points, "rotations": rotations}


func restart(player: AnimationPlayer) -> void:
	player.stop(true)
	player.play("RuyiMotion")
	player.advance(0.)


func read_clip(actor: Node3D, spec: Dictionary) -> Dictionary:
	var bones := actor.get_node("Character/Body/CharacterRig") as Skeleton3D
	var player := actor.get_node("RuyiMotionPlayer") as AnimationPlayer
	var anim := player.get_animation("RuyiMotion")
	var period := int(spec.period)
	if not anim or anim.get_track_count() != 22 or absf(anim.length * FPS - period) > .001:
		return {}
	var animated := []
	var names := []
	var ids := []
	var rest := []
	for part in SAMPLES:
		var index := bones.find_bone(part)
		if index < 0:
			return {}
		ids.append(index)
		rest.append(coords(bones.to_global(bones.get_bone_global_rest(index).origin)))
	var facing := bones.get_bone_global_rest(ids[0]).basis.z
	for track in anim.get_track_count():
		var joint := bones.find_bone(anim.track_get_path(track).get_subname(0))
		if joint < 0 or anim.track_get_key_count(track) != period + 1:
			return {}
		for t in period + 1:
			if absf(anim.track_get_key_time(track, t)*FPS-t) > .001:
				return {}
		if anim.track_get_type(track) == Animation.TYPE_ROTATION_3D and not joint in animated:
			animated.append(joint)
			names.append(String(bones.get_bone_name(joint)))
		elif anim.track_get_type(track) != Animation.TYPE_POSITION_3D or joint != ids[0]:
			return {}
	if animated.size() != 21:
		return {}
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	var samples := []
	var terminal := []
	var displacement := Vector3.ZERO
	var naive := {}
	var initial := actor.global_position
	for lap in 3:
		actor.global_position = initial + lap * displacement
		restart(player)
		for t in period:
			if absf(player.current_animation_position * FPS - t) > .001:
				push_error("Wrong animation time at ", lap, "/", t)
				return {}
			samples.append(pose(bones, ids, animated))
			player.advance(1. / FPS)
		terminal.append(pose(bones, ids, animated))
		if lap == 0:
			# Measure the actual reset without locomotion integration first.
			var endpoint := bones.to_global(bones.get_bone_global_pose(ids[0]).origin)
			restart(player)
			naive = pose(bones, ids, animated)
			if spec.mode == "travel":
				displacement = endpoint - bones.to_global(bones.get_bone_global_pose(ids[0]).origin)
				displacement.y = 0.
	# Three probes beyond lap 3 allow two velocity intervals on either side of its join.
	actor.global_position = initial + 3.*displacement
	restart(player)
	for t in 3:
		samples.append(pose(bones, ids, animated))
		player.advance(1. / FPS)
	# If frame zero has no sustained support, start three further laps within the
	# longest source support window. Do not edit, reorder or retime any keys.
	var phase := int(spec.phase)
	var shifted := []
	var phase_terminal := []
	if phase > 0:
		actor.global_position = initial
		restart(player)
		for t in phase:
			player.advance(1. / FPS)
		for offset in 3 * period + 3:
			var absolute_frame := offset + phase
			if absolute_frame % period == 0:
				actor.global_position = initial + floori(float(absolute_frame) / period) * displacement
				restart(player)
			if offset > 0 and offset % period == 0:
				# Explicitly restart at the selected phase, with travel already integrated.
				phase_terminal.append(pose(bones, ids, []).points)
				restart(player)
				player.advance(float(phase) / FPS)
			if absf(player.current_animation_position * FPS - (absolute_frame % period)) > .001:
				return {}
			shifted.append(pose(bones, ids, []).points)
			player.advance(1. / FPS)
	return {"period": period, "phase": phase, "shifted": shifted, "phaseTerminal": phase_terminal, "tracks": names,
			"engine": Engine.get_version_info().string,
			"targetYaw": atan2(facing.x, facing.z), "rest": rest,
			"delta": coords(displacement), "naive": naive, "samples": samples, "terminal": terminal}


func check() -> void:
	quit(1)
	var clips: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://cycles.json"))
	var report := {}
	for name in ["Idle", "Walk", "Run"]:
		var file: String = "res://" + name + ".tscn"
		if FileAccess.get_sha256(file) != clips[name].nativeSha256:
			push_error("Changed native clip ", name)
			return
		var actor := load(file).instantiate() as Node3D
		root.add_child(actor)
		var row := read_clip(actor, clips[name])
		actor.free()
		if row.is_empty():
			push_error("Failed native cycle playback ", name)
			return
		report[name] = row
	var output := FileAccess.open("res://trace.json", FileAccess.WRITE)
	if output == null:
		return
	output.store_string(JSON.stringify(report, "", true, true))
	output.close()
	print("Native three-lap trace ", report.Idle.period, " ", report.Walk.period, " ", report.Run.period)
	quit(0)
