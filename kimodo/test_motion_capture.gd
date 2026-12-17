extends "res://review.gd"

# Capture the same skinned actor and native animation used by the five-clip showcase.
# Only the 15 projected body landmarks below are used as evaluation truth.
const LANDMARKS := ["Hips", "Chest", "Head", "LeftUpperArm", "LeftLowerArm", "LeftHand",
		"RightUpperArm", "RightLowerArm", "RightHand", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
		"RightUpperLeg", "RightLowerLeg", "RightFoot"]
var index := 0
var direction: Vector3
var samples := []
var shot: Dictionary


func _ready() -> void:
	super._ready()
	show_data = false
	playing = false
	shot = JSON.parse_string(FileAccess.get_file_as_string("res://shot.json"))
	player.play(shot.action)
	frames = roundi(player.get_animation(shot.action).length * FPS) + 1
	frames = ceili(frames / float(shot.get("stride", 1)))
	player.seek(0., true)
	bones.force_update_all_bone_transforms()
	forward = (bones.get_bone_global_pose(bones.find_bone("Hips")).basis * Vector3.BACK).slide(Vector3.UP).normalized()
	direction = forward.rotated(Vector3.UP, deg_to_rad(shot.degrees))
	for marker in support:
		marker.visible = false
	trail.visible = false
	hud.hide()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 2.6
	print("Calibrated pose capture ", shot.action, ", ", shot.degrees, " degrees, ", frames, " frames")


func _process(_delta: float) -> void:
	if index >= frames:
		return
	player.seek(index * int(shot.get("stride", 1)) / FPS, true)
	bones.force_update_all_bone_transforms()
	var poses := []
	for name in LANDMARKS:
		var bone := bones.find_bone(name)
		if bone < 0:
			get_tree().quit(1)
			return
		var transform := bones.global_transform * bones.get_bone_global_pose(bone)
		# The robot has ear disks and a central visor. Use their mean as the head proxy.
		poses.append(transform * Vector3(0, .101, .0433) if name == "Head" else transform.origin)
	poses[0] = (poses[9]+poses[12])*.5
	poses[1] = (poses[3]+poses[6])*.5
	var focus: Vector3 = poses[0]
	focus.y = 1.
	camera.look_at_from_position(focus + direction*7., focus)
	var row := []
	for point in poses:
		var pixel := camera.unproject_position(point)
		row.append([pixel.x, pixel.y])
	samples.append(row)
	index += 1
	if index == frames:
		var out := FileAccess.open("res://truth.json", FileAccess.WRITE)
		var size := get_viewport().get_visible_rect().size
		out.store_string(JSON.stringify({"shot": shot, "fps": FPS, "frames": frames,
				"size": [size.x, size.y], "points": samples}, "", true, true))
		out.close()
