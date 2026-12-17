extends SceneTree

# Independent project load. Exercise the same scene, controller, inputs and camera as the game.
func _initialize() -> void:
	check.call_deferred()


func key(scene: Node3D, value: Key) -> void:
	var event := InputEventKey.new()
	event.keycode = value
	event.pressed = true
	scene._input(event)


func check() -> void:
	quit(1)
	var scene := load("res://main.tscn").instantiate() as Node3D
	root.add_child(scene)
	var player: AnimationPlayer = scene.player
	var bones: Skeleton3D = scene.bones
	if player.assigned_animation != "RuyiSequence" or scene.frames < 2:
		push_error("Review did not start ", player.assigned_animation, ", ", scene.frames)
		return
	for name in scene.details.names:
		if not player.has_animation(name):
			push_error("Missing named action ", name)
			return
	key(scene, KEY_SPACE)
	key(scene, KEY_RIGHT)
	if scene.playing or scene.frame != 1:
		push_error("Pause or step failed")
		return
	key(scene, KEY_LEFT)
	if scene.frame != 0:
		push_error("Rewind failed")
		return
	var click := InputEventMouseButton.new()
	click.button_index = MOUSE_BUTTON_LEFT
	click.pressed = true
	click.position = Vector2(640, 615) * scene.hud.size / Vector2(1280, 720)
	scene.hud._gui_input(click)
	if absi(scene.frame * 2 - scene.frames) > 1:
		push_error("Timeline seek failed ", scene.frame, ", HUD ", scene.hud.size)
		return
	key(scene, KEY_HOME)
	key(scene, KEY_D)
	if scene.frame != 0 or scene.show_data:
		push_error("Home or overlay toggle failed")
		return
	key(scene, KEY_D)
	key(scene, KEY_Q)
	if scene.show_comparison:
		push_error("Comparison display toggle failed")
		return
	key(scene, KEY_Q)
	if scene.details.has("footLockView"):
		var point: int = scene.frames - 21
		scene.go(point)
		var position: Vector3 = scene.paths[0][point]
		for mode in ["Before/RuyiSequence", "RuyiSequence"]:
			key(scene, KEY_L)
			if scene.frame != point or scene.playing or player.assigned_animation != mode or \
					scene.details.footLockView != (mode == "RuyiSequence") or \
					not position.is_equal_approx(scene.paths[0][point]) or \
					absf(player.current_animation_position * 30. - point) > .1:
				push_error("Failed to switch both the clip and diagnostic at frame ", point, " ", mode)
				return
	var extent := Rect2(Vector2(640, 360), Vector2.ZERO)
	var support := [0, 0]
	for t in scene.frames:
		scene.go(t)
		if abs(player.current_animation_position * 30 - t) > 0.1:
			push_error("Seek mismatch at frame ", t)
			return
		for side in 2:
			if scene.support[side].visible:
				support[side] += 1
		for j in bones.get_bone_count():
			if bones.get_bone_name(j) == "RigRoot":
				# Fixed reference for hip motion, never part of the visible skinned mesh.
				continue
			var point := bones.to_global(bones.get_bone_global_pose(j).origin)
			var pixel: Vector2 = scene.camera.unproject_position(point)
			if not pixel.is_finite() or scene.camera.is_position_behind(point):
				push_error("Invalid joint or camera at ", t, ", joint ", j)
				return
			extent = extent.expand(pixel)
	print("Interactive review verified, animated joint bounds ", extent, ", estimated support frames ", support)
	quit(0)
