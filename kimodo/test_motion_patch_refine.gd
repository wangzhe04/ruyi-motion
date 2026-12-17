extends SceneTree

# Only run inside the disposable verification project. Never save over an import.
const ARM := ["RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"]


func _initialize() -> void:
	apply.call_deferred()


func adjust(original: Animation, edited: Animation, track: int, joint: int, edge: Dictionary) -> bool:
	var first := int(edge.adjacentFrame)
	var prior: Quaternion = edited.track_get_key_value(track, first)
	var retained: Quaternion = original.track_get_key_value(track, first)
	var residual := (prior.inverse() * retained).normalized()
	if residual.w < 0.:
		residual = -residual
	var vector := Vector3(residual.x, residual.y, residual.z)
	var angle := 2. * atan2(vector.length(), residual.w)
	for k in edge.weights.size():
		var amount := float(edge.weights[k][joint])
		var f: int = first + int(edge.direction) * k
		if amount < 0. or amount * angle > deg_to_rad(6.) or f < 0 or f >= edited.track_get_key_count(track):
			return false
		if k == 0:
			edited.track_set_key_value(track, f, retained)
		elif angle > .0000001 and amount > 0.:
			var current: Quaternion = edited.track_get_key_value(track, f)
			var change := Quaternion(vector.normalized(), angle * amount)
			edited.track_set_key_value(track, f, (current * change).normalized())
	return true


func apply() -> void:
	quit(1)
	var plan: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://weights.json"))
	if FileAccess.file_exists("res://Adjusted.tscn"):
		return
	if FileAccess.get_sha256("res://Original.tscn") != plan.sha256.Original or FileAccess.get_sha256("res://Patched.tscn") != plan.sha256.Patched:
		return
	var first := load("res://Original.tscn").instantiate() as Node3D
	var second := load("res://Patched.tscn").instantiate() as Node3D
	var original := (first.get_node("RuyiMotionPlayer") as AnimationPlayer).get_animation("RuyiMotion")
	var edited := (second.get_node("RuyiMotionPlayer") as AnimationPlayer).get_animation("RuyiMotion")
	var selected := 0
	for track in edited.get_track_count():
		var name := String(edited.track_get_path(track).get_subname(0))
		if name not in ARM:
			continue
		if edited.track_get_type(track) != Animation.TYPE_ROTATION_3D or original.track_get_path(track) != edited.track_get_path(track):
			return
		for edge in plan.edges:
			if not adjust(original, edited, track, ARM.find(name), edge):
				return
		selected += 1
	var scene := PackedScene.new()
	if selected != 4 or scene.pack(second) != OK or ResourceSaver.save(scene, "res://Adjusted.tscn") != OK:
		return
	first.free()
	second.free()
	print("Saved separate arm review")
	quit(0)
