extends SceneTree

# Compare named animations from two independently saved and reloaded libraries.
const PARTS := ["UpperLeg", "LowerLeg", "Foot"]
const FEET := ["LeftFoot", "LeftToes", "RightFoot", "RightToes"]
var players := []
var bones := []


func _initialize() -> void:
	check.call_deferred()


func compare(name: String, evidence: Dictionary) -> int:
	var a: Animation = players[0].get_animation(name)
	var b: Animation = players[1].get_animation(name)
	if not a or not b or a.get_track_count() != b.get_track_count() or a.length != b.length:
		return -1
	var changed := {}
	for i in a.get_track_count():
		var path := a.track_get_path(i)
		if path != b.track_get_path(i) or a.track_get_type(i) != b.track_get_type(i) or \
				a.track_get_key_count(i) != b.track_get_key_count(i):
			return -1
		var role := String(path.get_subname(0))
		for t in a.track_get_key_count(i):
			if a.track_get_key_time(i, t) != b.track_get_key_time(i, t):
				return -1
			if a.track_get_key_value(i, t) == b.track_get_key_value(i, t):
				continue
			var side := "Left" if role.begins_with("Left") else "Right"
			if a.track_get_type(i) != Animation.TYPE_ROTATION_3D or not role.trim_prefix(side) in PARTS:
				push_error("Unexpected channel change ", role, " at ", t)
				return -1
			if not evidence.is_empty() and (not evidence[side][t] or t == 0 or t == evidence.frames-1):
				push_error("Changed an unplanted or protected key ", role, " at ", t)
				return -1
			changed[t] = true
	if evidence.is_empty():
		return changed.size()
	for player in players:
		player.play(name)
	for t in int(evidence.frames):
		for i in 2:
			players[i].seek(t / 30., true)
			bones[i].force_update_all_bone_transforms()
		for part in FEET:
			var old: Transform3D = bones[0].get_bone_global_pose(bones[0].find_bone(part))
			var next: Transform3D = bones[1].get_bone_global_pose(bones[1].find_bone(part))
			var rotation := old.basis.get_rotation_quaternion().angle_to(next.basis.get_rotation_quaternion())
			if old.origin.distance_to(next.origin) > .03001 or absf(old.origin.y-next.origin.y) > .00001 or \
					rad_to_deg(rotation) > .12:
				push_error("Changed ankle orientation, height or exceeded correction limit ", part, " at ", t)
				return -1
	return changed.size()


func check() -> void:
	quit(1)
	var checks: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://support.json"))
	for file in ["Baseline.tscn", "Actions.tscn"]:
		var rig := load("res://" + file).instantiate() as Node3D
		root.add_child(rig)
		players.append(rig.get_node("RuyiMotionPlayer"))
		bones.append(rig.get_node("Character/Body/CharacterRig"))
	var results := {}
	for name in checks:
		var count := compare(name, checks[name])
		if count < 0 or count != checks[name].adjustedFrames:
			push_error("Native changed frame mismatch for ", name, " observed ", count)
			return
		results[name] = count
	if compare("RuyiSequence", {}) < 0:
		return
	print("Native foot corrections verified ", results)
	quit(0)
