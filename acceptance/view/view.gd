extends Node3D
# Usage: -- <asset name> <car:0/1> <cam:side|front|quarter> <json overlay or ->
var player: AnimationPlayer
var n := 0
var cam := Camera3D.new()
var target := Vector3.ZERO
var skel: Skeleton3D
var off := Vector3(3.2, 1.6, 0)
var follow := true
var fixed := Vector3.ZERO
var doors := []
var movers := []
var lens := {}
var shown := false
func mat(c: Color, a := 1.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(c, a)
	if a < 1.0:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m
func box(lo: Vector3, hi: Vector3, c: Color, a := 1.0) -> MeshInstance3D:
	var b := BoxMesh.new()
	b.size = hi - lo
	var i := MeshInstance3D.new()
	i.mesh = b
	i.position = (lo + hi) / 2
	i.material_override = mat(c, a)
	add_child(i)
	return i
func find(node: Node, kind: String) -> Node:
	if node.is_class(kind):
		return node
	for c in node.get_children():
		var r := find(c, kind)
		if r:
			return r
	return null
func _ready() -> void:
	var args := OS.get_cmdline_user_args()
	var packed := load("res://RuyiMotion/%s.tscn" % args[0]) as PackedScene
	if packed == null:
		set_process(false)
		get_tree().quit(1)
		return
	var scene := packed.instantiate()
	add_child(scene)
	player = scene.get_node("RuyiMotionPlayer") if scene.has_node("RuyiMotionPlayer") else find(scene, "AnimationPlayer")
	skel = find(scene, "Skeleton3D")
	player.play("RuyiMotion")
	player.pause()
	box(Vector3(-8, -0.05, -8), Vector3(8, 0, 8), Color("33414f"))
	for k in range(-8, 9):
		box(Vector3(k - .01, 0, -8), Vector3(k + .01, .002, 8), Color("516273"))
		box(Vector3(-8, 0, k - .01), Vector3(8, .002, k + .01), Color("516273"))
	if args.size() > 3 and args[3] != "-":
		var spec: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(args[3]))
		lens = spec
		for b in spec.boxes:
			box(Vector3(b.min[0], b.min[1], b.min[2]), Vector3(b.max[0], b.max[1], b.max[2]), Color(b.color), b.get("alpha", 1.0))
		for d in spec.get("doors", []):
			var pivot := Node3D.new()
			pivot.position = Vector3(d.origin[0], d.origin[1], d.origin[2])
			add_child(pivot)
			for b in d.boxes:
				var part := box(Vector3(b.min[0], b.min[1], b.min[2]), Vector3(b.max[0], b.max[1], b.max[2]), Color(b.color))
				part.reparent(pivot)
			doors.append([pivot, d.degrees])
		for d in spec.get("movers", []):
			var part := Node3D.new()
			add_child(part)
			for b in d.boxes:
				box(Vector3(b.min[0], b.min[1], b.min[2]), Vector3(b.max[0], b.max[1], b.max[2]), Color(b.color)).reparent(part)
			movers.append([part, d.path])
		if spec.has("actor"):
			scene.position = Vector3(spec.actor[0], 0, spec.actor[1])
			scene.rotation.y = deg_to_rad(spec.get("actorYaw", 0.0))
		if spec.has("cam"):
			fixed = Vector3(spec.cam[0], spec.cam[1], spec.cam[2])
		if spec.has("target"):
			follow = false
			target = Vector3(spec.target[0], spec.target[1], spec.target[2])
	var o: Dictionary = {"side": Vector3(3.4, .8, 0), "front": Vector3(0, .8, 3.6), "quarter": Vector3(2.6, 1.3, 2.6), "back": Vector3(-2.8, 1.5, -2.4), "left": Vector3(-3.6, .9, 0), "rear": Vector3(2.5, 1.3, -2.6), "top": Vector3(.01, 5, 0)}
	off = fixed if fixed != Vector3.ZERO else o[args[2]]
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-50, 35, 0)
	light.shadow_enabled = true
	add_child(light)
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color("1b2531")
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color.WHITE
	env.environment.ambient_light_energy = .5
	add_child(env)
	cam.fov = lens.get("fov", 42.0)
	add_child(cam)
	cam.current = true
	step()
func step() -> void:
	player.seek(n / 30.0, true)
	for d in doors:
		d[0].rotation.y = deg_to_rad(d[1][mini(n, d[1].size() - 1)])
	for d in movers:
		var at: Array = d[1][mini(n, d[1].size() - 1)]
		d[0].position = Vector3(at[0], at[1], at[2])
		d[0].quaternion = Quaternion(at[3], at[4], at[5], at[6]).normalized()
	if follow:
		var id := 0
		for b in skel.get_bone_count():
			if skel.get_bone_name(b).to_lower() in ["hips", "pelvis"]:
				id = b
		var h := skel.global_transform * skel.get_bone_global_pose(id).origin
		target = Vector3(h.x, .85, h.z)
	cam.position = target + off
	cam.look_at(target)
	for v in lens.get("views", []):
		if int(v.frame) <= n:
			lens.merge(v, true)
			cam.fov = v.fov
	if lens.has("eye"):
		cam.position = Vector3(lens.eye[0], lens.eye[1], lens.eye[2])
		cam.look_at(Vector3(lens.look[0], lens.look[1], lens.look[2]))
		cam.rotate_object_local(Vector3(0, 0, 1), deg_to_rad(lens.get("roll", 0.0)))
func _process(_d: float) -> void:
	# The first picture is taken after this call, and it has to show the first frame.
	if not shown:
		shown = true
		return
	n += 1
	step()
	if n >= roundi(player.current_animation_length * 30.0):
		get_tree().quit()
