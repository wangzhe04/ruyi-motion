extends SceneTree


func _initialize() -> void:
	check.call_deferred()


func key(scene: Node, code: Key) -> void:
	var event := InputEventKey.new()
	event.keycode = code
	event.pressed = true
	scene._input(event)


func check() -> void:
	quit(1)
	var scene := load("res://main.tscn").instantiate() as Node3D
	root.add_child(scene)
	var extent := Rect2(Vector2(800., 350.), Vector2.ZERO)
	var worst := 0.
	for i in 2:
		var clip: Dictionary = scene.scene_data.clips[i]
		var bones: Skeleton3D = scene.skeletons[i]
		var peak := 0.
		var worst_frame := 0
		var outside := 0
		var positions: Array[Vector2] = []
		for t in 60:
			scene.go(t)
			var actual: Vector2 = scene.actual_xz(i)
			positions.append(actual)
			var residual := actual.distance_to(Vector2(clip.xz[t][0], clip.xz[t][1]))
			worst = maxf(worst, residual)
			var error := actual.distance_to(Vector2(0., t * 2. / 59.))
			if residual > .00001 or absf(error-clip.errorMetres[t]) > .00001:
				push_error("Source XZ registration mismatch at ", i, "/", t, " ", actual, " ", clip.xz[t])
				return
			if error > peak:
				peak = error
				worst_frame = t
			if error > .1:
				outside += 1
			for j in bones.get_bone_count():
				if bones.get_bone_name(j) == "RigRoot":
					continue
				var point := bones.to_global(bones.get_bone_global_pose(j).origin)
				var screen: Vector2 = scene.camera.unproject_position(point) * Vector2(1600, 900) / scene.hud.size
				if not screen.is_finite() or screen.y < 186. or screen.y > 547. or int(screen.x/800.) != i:
					push_error("Joint outside the viewport ", t, " ", screen)
					return
				extent = extent.expand(screen)
		if outside != clip.excessFrames or worst_frame != clip.peakFrame or absf(peak-clip.peakMetres) > .00001:
			push_error("Different selection after native replay")
			return
		for t in 60:
			var a := maxi(t-2, 0)
			var b := mini(t+2, 59)
			var speed := positions[b].distance_to(positions[a]) * 30. / (b-a)
			if absf(speed-clip.speed[t]) > .0001:
				push_error("Speed mismatch ", t)
				return
		if absf(positions[0].distance_to(positions[6])*5. - clip.startSpeed) > .0001:
			push_error("Start speed mismatch")
			return
	key(scene, KEY_HOME)
	key(scene, KEY_RIGHT)
	key(scene, KEY_SPACE)
	if scene.frame != 1 or not scene.playing:
		return
	for i in 2:
		key(scene, KEY_2 if i else KEY_1)
		if scene.frame != scene.scene_data.clips[i].peakFrame or scene.playing:
			return
		var click := InputEventMouseButton.new()
		click.button_index = MOUSE_BUTTON_LEFT
		click.pressed = true
		click.position = Vector2(404.+i*800, 680) * scene.hud.size / Vector2(1600., 900.)
		scene.hud._gui_input(click)
		if scene.frame != 30:
			push_error("Chart click failed ", scene.frame)
			return
	for t in scene.SEQUENCE:
		scene.sample(t)
		var expected: int = t if t < 60 else scene.scene_data.clips[0].peakFrame if t < 120 else \
				floori((t-120)*.5) if t < 240 else 59
		if scene.frame != expected:
			push_error("Playback timing mismatch ", t, " ", scene.frame)
			return
	print("Route comparison verified, maximum root error ", worst, " m, joint bounds ", extent)
	quit(0)
