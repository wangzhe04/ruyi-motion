extends Node3D

@onready var player: AnimationPlayer = $Performance/RuyiMotionPlayer
@onready var bones: Skeleton3D = $Performance/Character/Body/CharacterRig
@onready var hud: Control = $HUD/Overlay
var camera := Camera3D.new()
var trail: MeshInstance3D
var support: Array[MeshInstance3D] = []
var paths := [PackedVector3Array(), PackedVector3Array(), PackedVector3Array()]
var details: Dictionary
var alternate: Dictionary = {}
var frames := 0
var frame := 0
var playhead := 0.0
var playing := true
var orbit := 0.0
var forward := Vector3.BACK
var show_data := true
var show_comparison := true
var record_mode := false
const FPS := 30.0


func _ready() -> void:
	details = JSON.parse_string(FileAccess.get_file_as_string("res://review.json"))
	frames = int(details.framesChecked)
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	if details.has("baselineScene"):
		alternate = JSON.parse_string(FileAccess.get_file_as_string(details.baselineReview))
		var other := load(details.baselineScene).instantiate() as Node3D
		var original: AnimationPlayer = other.get_node("RuyiMotionPlayer")
		player.add_animation_library("Before", original.get_animation_library(""))
		other.free()
	player.play("RuyiSequence")
	sample_paths()
	build_stage()
	hud.setup(self)
	record_mode = OS.get_cmdline_user_args().has("--capture")
	seek_frame(0)
	print("Ruyi motion review loaded ", frames, " native frames, ", details.names.size(), " actions")


func sample_paths() -> void:
	paths = [PackedVector3Array(), PackedVector3Array(), PackedVector3Array()]
	var targets := [bones.find_bone("Hips"), bones.find_bone("LeftFoot"), bones.find_bone("RightFoot")]
	var floor_samples: Array[float] = []
	for t in frames:
		player.seek(t / FPS, true)
		bones.force_update_all_bone_transforms()
		if t == 0:
			forward = (bones.get_bone_global_pose(targets[0]).basis * Vector3.BACK).slide(Vector3.UP).normalized()
		for j in targets.size():
			var p := bones.get_bone_global_pose(targets[j]).origin
			paths[j].append(p)
			if j > 0:
				floor_samples.append(p.y)
	floor_samples.sort()
	# A single stage offset for the whole performance. Never pin or re-pose animated feet here.
	var floor_height := floor_samples[int(floor_samples.size() * 0.015)] - 0.106
	$Performance.position.y = -floor_height
	for path in paths:
		for i in path.size():
			path[i].y -= floor_height


func unlit(color: Color) -> StandardMaterial3D:
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.albedo_color = color
	if color.a < 1.0:
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return mat


func geometry(shape: Mesh, mat: Material, position_: Vector3) -> MeshInstance3D:
	var instance := MeshInstance3D.new()
	instance.mesh = shape
	instance.material_override = mat
	instance.position = position_
	instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(instance)
	return instance


func lamp(tint: Color, energy: float, direction: Vector3, shadows := false) -> void:
	var light := DirectionalLight3D.new()
	light.light_color = tint
	light.light_energy = energy
	light.shadow_enabled = shadows
	light.directional_shadow_max_distance = 14
	light.shadow_bias = 0.06
	add_child(light)
	light.look_at_from_position(direction, Vector3.ZERO)


func build_stage() -> void:
	var world := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color("101c2a")
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("bed7eb")
	env.ambient_light_energy = 0.66
	env.fog_enabled = true
	env.fog_light_color = Color("112337")
	env.fog_density = 0.009
	world.environment = env
	add_child(world)
	add_child(camera)
	camera.fov = 26
	camera.current = true
	lamp(Color("fff4dc"), 1.22, Vector3(3, 5, 4), true)
	lamp(Color("98d9ff"), 0.60, Vector3(-4, 1, 2))
	lamp(Color("89d2ff"), 1.38, Vector3(-3, 3, -4))
	var plane := PlaneMesh.new()
	plane.size = Vector2(140, 140)
	var surface := StandardMaterial3D.new()
	surface.albedo_color = Color("1a2a3b")
	surface.roughness = 1
	geometry(plane, surface, Vector3.ZERO)
	var grid := ImmediateMesh.new()
	grid.surface_begin(Mesh.PRIMITIVE_LINES)
	for i in range(-96, 97):
		var k := i * 0.5
		grid.surface_add_vertex(Vector3(k, 0.002, -48))
		grid.surface_add_vertex(Vector3(k, 0.002, 48))
		grid.surface_add_vertex(Vector3(-48, 0.002, k))
		grid.surface_add_vertex(Vector3(48, 0.002, k))
	grid.surface_end()
	geometry(grid, unlit(Color(0.45, 0.66, 0.78, 0.12)), Vector3.ZERO)
	trail = geometry(ImmediateMesh.new(), unlit(Color("4cd8c6")), Vector3.ZERO)
	for side in 2:
		var ring := TorusMesh.new()
		ring.inner_radius = 0.131
		ring.outer_radius = 0.145
		support.append(geometry(ring, unlit(Color("81edcd") if side == 0 else Color("f9b059")), Vector3.ZERO))


func speed(j: int, at: int) -> float:
	var a := maxi(0, at - 2)
	var b := mini(frames - 1, at + 2)
	return (paths[j][b] - paths[j][a]).slide(Vector3.UP).length() * FPS / (b - a)


func seek_frame(t: int) -> void:
	frame = clampi(t, 0, frames - 1)
	player.seek(frame / FPS, true)
	bones.force_update_all_bone_transforms()
	var focus := Vector3.ZERO
	for n in range(frame - 8, frame + 9):
		focus += paths[0][clampi(n, 0, frames - 1)] / 17.0
	focus.y = 0.78
	var angle := 0.80 + orbit + 0.16 * frame / frames
	var offset := forward.rotated(Vector3.UP, angle)
	focus += offset.cross(Vector3.UP) * 0.29
	camera.look_at_from_position(focus + offset * 7.32 + Vector3.UP * 1.34, focus)
	var line := trail.mesh as ImmediateMesh
	line.clear_surfaces()
	if show_data and frame > 1:
		line.surface_begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
		for n in range(maxi(0, frame - 120), frame + 1):
			var start: Vector3 = paths[0][n]
			start.y = 0.007
			var velocity: Vector3 = paths[0][mini(n + 1, frames - 1)] - paths[0][maxi(0, n - 1)]
			var normal := velocity.cross(Vector3.UP).normalized() * 0.012
			line.surface_add_vertex(start + normal)
			line.surface_add_vertex(start - normal)
		line.surface_end()
	for side in 2:
		var foot: Vector3 = paths[side + 1][frame]
		support[side].visible = show_data and speed(side + 1, frame) < 0.48 and foot.y < 0.185
		foot.y = 0.012
		support[side].position = foot
	hud.queue_redraw()


func go(t: int) -> void:
	playing = false
	playhead = float(clampi(t, 0, frames - 1))
	seek_frame(int(playhead))


func _process(delta: float) -> void:
	if playing:
		var current := int(playhead) % frames
		if current != frame:
			seek_frame(current)
		playhead += 1.0 if record_mode else delta * FPS


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_SPACE:
				playing = not playing
				hud.queue_redraw()
			KEY_LEFT: go(frame - 1)
			KEY_RIGHT: go(frame + 1)
			KEY_HOME: go(0)
			KEY_D:
				show_data = not show_data
				seek_frame(frame)
			KEY_Q:
				show_comparison = not show_comparison
				hud.queue_redraw()
			KEY_L:
				if not alternate.is_empty() and not event.echo:
					var previous := details
					details = alternate
					alternate = previous
					player.play("RuyiSequence" if details.footLockView else "Before/RuyiSequence", 0.0)
					sample_paths()
					seek_frame(frame)
	elif event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_RIGHT:
		orbit += event.relative.x * 0.01
		seek_frame(frame)
