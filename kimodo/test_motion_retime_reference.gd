extends "res://motion_editor_rig.gd"

# Developer fixture only, executed in a fresh directory. The review copy uses
# one common root height. Keep the actual two independently imported scenes.
func _initialize() -> void:
	quit(1)
	request = {"character": "res://Walker.tscn", "skeleton": ""}
	if not FileAccess.file_exists("res://reference.json"):
		var data := probe()
		if data.is_empty():
			return
		var file := FileAccess.open("res://probe.json", FileAccess.WRITE)
		file.store_string(JSON.stringify(data, "", true, true))
		file.close()
		print("Probed retiming fixture")
		quit(0)
		return
	var plan: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://reference.json"))
	for name in ["Walker", "Original", "Patched"]:
		if FileAccess.get_sha256("res://"+name+".tscn") != plan.sha256[name]:
			return
	var actor := load_rig("res://Patched.tscn")
	var source := load_rig("res://Original.tscn")
	var edited := (actor.get_node("RuyiMotionPlayer") as AnimationPlayer).get_animation("RuyiMotion")
	var prior := (source.get_node("RuyiMotionPlayer") as AnimationPlayer).get_animation("RuyiMotion")
	var changed := 0
	for track in edited.get_track_count():
		if edited.track_get_type(track) != Animation.TYPE_POSITION_3D:
			continue
		if String(edited.track_get_path(track).get_subname(0)) != "Hips" or prior.track_get_path(track) != edited.track_get_path(track):
			return
		var count := edited.track_get_key_count(track)
		if count != plan.origin.size() or count != prior.track_get_key_count(track):
			return
		for i in count:
			var current: Vector3 = edited.track_get_key_value(track,i)
			var previous: Vector3 = prior.track_get_key_value(track,i)
			var desired := vector(plan.origin[i])
			if current != vector(plan.patched[i]) or previous != vector(plan.original[i]):
				push_error("Unexpected authored position at frame ", i)
				return
			if current.x != desired.x or current.z != desired.z or absf(current.y - desired.y) > .001:
				return
			edited.track_set_key_value(track,i,desired)
		changed += 1
	if changed != 1 or not save_rig(actor,"res://Adjusted.tscn"):
		return
	actor.free()
	source.free()
	print("Saved separate ground reference review")
	quit(0)
