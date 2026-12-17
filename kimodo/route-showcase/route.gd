extends Node3D

const COLORS := [Color("ffac71"), Color("60e6cb")]
const SEQUENCE := 330
const FPS := 30.
const HEIGHT := 5.55
@onready var actors := [$First, $Second]
@onready var hud: Control = $HUD/Overlay
var scene_data: Dictionary
var camera := Camera3D.new()
var players: Array[AnimationPlayer] = []
var skeletons: Array[Skeleton3D] = []
var starts: Array[Vector3] = []
var markers: Array[MeshInstance3D] = []
var targets: Array[MeshInstance3D] = []
var playing := true
var recording := false
var frame := 0
var phase := 0
var cursor := 0.


func _ready() -> void:
	scene_data = JSON.parse_string(FileAccess.get_file_as_string("res://route.json"))
	recording = OS.get_cmdline_user_args().has("--capture")
	build_stage()
	for i in 2:
		var clip: Dictionary = scene_data.clips[i]
		var bones: Skeleton3D = actors[i].get_node("Character/Body/CharacterRig")
		var player: AnimationPlayer = actors[i].get_node("RuyiMotionPlayer")
		skeletons.append(bones)
		players.append(player)
		player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
		player.play("RuyiMotion")
		# Only one fixed transform per stage. Undo the character's rest yaw and
		# leg-length scaling, then restore the source's initial XZ, not its goal.
		var rest := bones.get_bone_global_rest(bones.find_bone("Hips"))
		var align := Basis(Vector3.UP, clip.sourceYaw) * rest.basis.inverse()
		actors[i].basis = align.scaled(Vector3.ONE / float(clip.scale))
		var offset := camera.basis.x * (1 if i else -1) * HEIGHT * 400. / 900. - Vector3.BACK
		starts.append(offset)
		actors[i].position = offset + Vector3(clip.xz[0][0], 0., clip.xz[0][1])
		lane(offset, i)
	hud.setup(self)
	seek(0)
	print("Ruyi route loaded, 2 native players, 60 keys per take")


func shape(mesh: Mesh, color: Color, at: Vector3, flat := true) -> MeshInstance3D:
	var item := MeshInstance3D.new()
	var material := StandardMaterial3D.new()
	if flat:
		material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	if color.a < 1.:
		material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	material.albedo_color = color
	item.material_override = material
	item.mesh = mesh
	item.position = at
	item.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(item)
	return item


func lamp(color: Color, power: float, direction: Vector3, shadows := false) -> void:
	var light := DirectionalLight3D.new()
	light.light_color = color
	light.light_energy = power
	light.shadow_enabled = shadows
	light.directional_shadow_max_distance = 18.
	light.shadow_bias = .055
	add_child(light)
	light.look_at_from_position(direction, Vector3.ZERO)


func build_stage() -> void:
	var world := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color("182f44")
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("bbdcf7")
	env.ambient_light_energy = .65
	env.fog_enabled = true
	env.fog_light_color = Color("112334")
	env.fog_density = .022
	world.environment = env
	add_child(world)
	add_child(camera)
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = HEIGHT
	camera.current = true
	camera.look_at_from_position(Vector3(-7, 2.27, 3.65), Vector3(0, .27, 0))
	lamp(Color("fff1db"), 1.15, Vector3(-4, 6, 3), true)
	lamp(Color("a3cfff"), .57, Vector3(1, 4, -4))
	lamp(Color("78d4ff"), 1.3, Vector3(4, 3, 2))
	var ground := PlaneMesh.new()
	ground.size = Vector2(60, 60)
	shape(ground, Color("152c40"), Vector3.ZERO, false)
	var mesh := ImmediateMesh.new()
	mesh.surface_begin(Mesh.PRIMITIVE_LINES)
	for n in range(-32, 33):
		var k := n * .5
		mesh.surface_add_vertex(Vector3(k, .002, -16.))
		mesh.surface_add_vertex(Vector3(k, .002, 16.))
		mesh.surface_add_vertex(Vector3(-16., .002, k))
		mesh.surface_add_vertex(Vector3(16., .002, k))
	mesh.surface_end()
	shape(mesh, Color(.5, .76, .95, .11), Vector3.ZERO)


func lane(start: Vector3, i: int) -> void:
	var mesh := ImmediateMesh.new()
	mesh.surface_begin(Mesh.PRIMITIVE_LINES)
	for k in 20:
		mesh.surface_add_vertex(Vector3(0., .005, k*.1))
		mesh.surface_add_vertex(Vector3(0., .005, k*.1+.065))
	for k in 5:
		var span := .37 if k in [0, 4] else .13
		mesh.surface_add_vertex(Vector3(span, .005, k*.5))
		mesh.surface_add_vertex(Vector3(-span, .005, k*.5))
	mesh.surface_end()
	shape(mesh, Color(.92, .97, 1., .71), start)
	var ring := TorusMesh.new()
	ring.inner_radius = .164
	ring.outer_radius = .185
	targets.append(shape(ring, Color("f7fcff"), start))
	var actual := CylinderMesh.new()
	actual.top_radius = .054
	actual.bottom_radius = .054
	actual.height = .015
	markers.append(shape(actual, COLORS[i], start))


func actual_xz(i: int) -> Vector2:
	var measured := hip(i) - starts[i]
	return Vector2(measured.x, measured.z)


func hip(i: int) -> Vector3:
	var bones := skeletons[i]
	var local := bones.get_bone_global_pose(bones.find_bone("Hips")).origin
	return bones.to_global(local)


func seek(t: int) -> void:
	frame = clampi(t, 0, 59)
	for i in 2:
		players[i].seek(frame / FPS, true)
		skeletons[i].force_update_all_bone_transforms()
		var measured := actual_xz(i)
		markers[i].position = starts[i] + Vector3(measured.x, .018, measured.y)
		targets[i].position = starts[i] + Vector3(0., .014, 2.*frame/59.)
	hud.queue_redraw()


func sample(t: int) -> void:
	var moment := t % SEQUENCE
	if moment < 60:
		phase = 0
		seek(moment)
	elif moment < 120:
		phase = 1
		seek(scene_data.clips[0].peakFrame)
	elif moment < 240:
		phase = 2
		seek(floori((moment-120)*.5))
	else:
		phase = 3
		seek(59)


func go(t: int) -> void:
	playing = false
	phase = 0
	seek(t)
	cursor = frame


func _process(delta: float) -> void:
	if playing:
		sample(int(cursor))
		cursor += 1. if recording else delta*FPS


func _input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_SPACE:
				playing = not playing
				hud.queue_redraw()
			KEY_HOME: go(0)
			KEY_LEFT: go(frame-1)
			KEY_RIGHT: go(frame+1)
			KEY_1: go(scene_data.clips[0].peakFrame)
			KEY_2: go(scene_data.clips[1].peakFrame)
