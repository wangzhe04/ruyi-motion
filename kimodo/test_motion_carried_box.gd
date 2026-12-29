extends Node3D

# Display the same source FK samples twice. No pose edits or simulated grasp.
const INK := Color("0b1928")
const WHITE := Color("f4f9fe")
const LIGHT := Color("a1bbce")
const PASS := Color("67ebc8")
const WAIT := Color("ffbc64")
const HIT := Color("ff735e")
const TICKS := 282
var proof: Dictionary
var lanes := []
var overlay := Control.new()
var regular := SystemFont.new()
var bold := SystemFont.new()
var mono := SystemFont.new()
var peak: float
var frame := 0.0
var tick := 0.0
var paused := false
var capture := false


func vec(array: Array) -> Vector3:
	return Vector3(array[0], array[1], array[2])


func joint(index: int, at: float) -> Vector3:
	var lo := floori(at)
	var hi := mini(lo + 1, int(proof.sourceFrames) - 1)
	return vec(proof.points[lo][index]).lerp(vec(proof.points[hi][index]), at - lo)


func palm(side: int, at: float) -> Vector3:
	var lo := floori(at)
	var hi := mini(lo + 1, int(proof.sourceFrames) - 1)
	return vec(proof.hands[lo][side]).lerp(vec(proof.hands[hi][side]), at - lo)


func shape(parent: Node3D, mesh: Mesh, color: Color, flat := false) -> MeshInstance3D:
	var node := MeshInstance3D.new()
	node.mesh = mesh
	var material := StandardMaterial3D.new()
	if flat:
		material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	if color.a < 1.0:
		material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	material.albedo_color = color
	node.material_override = material
	parent.add_child(node)
	return node


func block(parent: Node3D, size: Vector3, pos: Vector3, color: Color, flat := false) -> MeshInstance3D:
	var mesh := BoxMesh.new()
	mesh.size = size
	var node := shape(parent, mesh, color, flat)
	node.position = pos
	return node


func stick(parent: Node3D, radius: float, color: Color, flat := false) -> MeshInstance3D:
	var mesh := CapsuleMesh.new()
	mesh.radius = radius
	mesh.radial_segments = 20
	mesh.rings = 6
	return shape(parent, mesh, color, flat)


func between(node: MeshInstance3D, a: Vector3, b: Vector3) -> void:
	var axis := b-a
	node.position = (a+b)*0.5
	node.mesh.height = axis.length() + node.mesh.radius*2
	if axis.length_squared() > 0.000001:
		node.quaternion = Quaternion(Vector3.UP, axis.normalized())


func build_lane(index: int) -> Dictionary:
	var base := Node3D.new()
	add_child(base)
	base.position.x = (-2.62 if index == 0 else 2.62) - 0.25
	var spec: Dictionary = proof.scenarios[index].box
	var size := vec(spec.sizeMetres)
	var pillars := []
	var markers := []
	var overlaps := []
	for box in spec.obstacles:
		var lo := vec(box.boxMin)
		var hi := vec(box.boxMax)
		pillars.append(AABB(lo, hi-lo))
		# Keep the jamb translucent so it cannot hide the actual prop crossing.
		block(base, hi-lo, (lo+hi)*0.5, Color("5d849d70"))
		overlaps.append(block(base, Vector3.ONE, Vector3.ZERO, HIT, true))
		var x := hi.x if lo.x < 0 else lo.x
		var marker := block(base, Vector3(.018, hi.y, .206), Vector3(x, hi.y/2, 1.85), PASS, true)
		markers.append(marker)
		for i in 8:
			var mid_x := x + (-.065 if lo.x < 0 else .065)
			block(base, Vector3(.09, .009, .01), Vector3(mid_x, .25*(1+i), 1.957), LIGHT, true)
	for x in [-.23, .73]:
		block(base, Vector3(.009, .002, 5), Vector3(x, .005, 1.85), Color("49768a"), true)
	var armature := []
	for edge in proof.edges:
		armature.append(stick(base, proof.radiusMetres, WHITE))
	var guides := []
	for i in 2:
		guides.append(stick(base, .009, WAIT, true))
	var carried := block(base, size, Vector3.ZERO, PASS)
	for ratio in [-.32, .32]:
		block(carried, Vector3(.028, size.y+.005, size.z+.005),
				Vector3(ratio*size.x, 0, 0), Color("223743"))
	return {"spec": spec, "edges": armature, "prop": carried, "walls": pillars, "markers": markers,
			"guides": guides, "overlaps": overlaps, "size": size, "depth": 0.0, "held": false,
			"tint": PASS if index == 0 else WAIT}


func center(spec: Dictionary, at: float) -> Vector3:
	return (palm(0, at) + palm(1, at))*0.5 + vec(spec.offsetMetres)


func depth_at(moving: AABB, wall: AABB) -> float:
	if not moving.intersects(wall):
		return 0.
	# Minimum separation along any axis, including containment.
	var depth := (moving.end-wall.position).min(wall.end-moving.position)
	return minf(depth.x, minf(depth.y, depth.z))


func pose(at: float) -> void:
	frame = at
	for lane in lanes:
		for i in proof.edges.size():
			var edge: Array = proof.edges[i]
			between(lane.edges[i], joint(edge[0], at), joint(edge[1], at))
		var held: bool = at >= lane.spec.startFrame and at <= lane.spec.endFrame-1
		lane.held = held
		lane.prop.visible = held
		lane.prop.position = center(lane.spec, at)
		for i in 2:
			lane.guides[i].visible = held
			between(lane.guides[i], palm(i, at), lane.prop.position)
		var moving := AABB(lane.prop.position-lane.size*.5, lane.size)
		lane.depth = 0.
		for i in lane.walls.size():
			var wall: AABB = lane.walls[i]
			var depth := depth_at(moving, wall) if held else 0.
			lane.markers[i].material_override.albedo_color = HIT if depth > .00001 else PASS
			lane.depth = maxf(lane.depth, depth)
			var overlap: MeshInstance3D = lane.overlaps[i]
			overlap.visible = depth > .00001
			if overlap.visible:
				var contact := moving.intersection(wall)
				overlap.mesh.size = contact.size + Vector3.ONE*.012
				overlap.position = contact.get_center()
		lane.prop.material_override.albedo_color = lane.tint
	overlay.queue_redraw()


func _ready() -> void:
	proof = JSON.parse_string(FileAccess.get_file_as_string("res://proof.json"))
	var metrics: Dictionary = proof.scenarios[1].metrics
	peak = metrics.carriedBoxPeakFrame + metrics.carriedBoxPeakFraction
	var world := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = INK
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("c6e3f9")
	env.ambient_light_energy = .68
	world.environment = env
	add_child(world)
	var lamp := DirectionalLight3D.new()
	lamp.light_energy = 1.4
	lamp.shadow_enabled = true
	lamp.directional_shadow_max_distance = 18
	add_child(lamp)
	lamp.look_at_from_position(Vector3(2, 5, 3), Vector3.ZERO)
	var camera := Camera3D.new()
	add_child(camera)
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 6.1
	camera.look_at_from_position(Vector3(0, 7., 9.85), Vector3(0, 1., 1.85))
	camera.current = true
	block(self, Vector3(24, .02, 24), Vector3(0, -.01, 0), Color("1d3244"))
	for i in 2:
		lanes.append(build_lane(i))
	var layer := CanvasLayer.new()
	add_child(layer)
	layer.add_child(overlay)
	overlay.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	overlay.draw.connect(draw_hud)
	regular.font_names = PackedStringArray(["Segoe UI", "Microsoft YaHei UI", "Noto Sans CJK SC"])
	bold.font_names = regular.font_names
	bold.font_weight = 700
	mono.font_names = PackedStringArray(["Cascadia Mono", "Consolas", "DejaVu Sans Mono"])
	capture = OS.get_cmdline_user_args().has("--capture")
	pose(0.)
	print("Carried box loaded ", proof.sourceFrames, " source frames")
	if OS.get_cmdline_user_args().has("--verify"):
		verify()


func label(value: String, x: float, y: float, font: Font, points: int, color: Color) -> void:
	overlay.draw_string(font, Vector2(x, y), value, HORIZONTAL_ALIGNMENT_LEFT, -1, points, color)


func draw_hud() -> void:
	overlay.draw_set_transform(Vector2.ZERO, 0, overlay.size/Vector2(1280, 720))
	overlay.draw_rect(Rect2(0, 0, 1280, 135), INK)
	overlay.draw_rect(Rect2(0, 603, 1280, 117), INK)
	overlay.draw_line(Vector2(42, 66), Vector2(1238, 66), Color("284458"), 1.)
	overlay.draw_line(Vector2(640, 87), Vector2(640, 601), Color("426378"), 1.5)
	label("Ruyi Motion  2.0", 42, 47, bold, 25, PASS)
	label("双手搬运   /   门框净空", 273, 47, bold, 24, WHITE)
	label("门宽 96 cm    ·    同一条行走轨迹    ·    1/4 倍速", 813, 45, regular, 18, LIGHT)
	for i in 2:
		var lane: Dictionary = lanes[i]
		var x := 42 + i*640
		var color := PASS if i == 0 else HIT
		label("道具宽度  %d cm" % roundi(lane.size.x*100), x, 108, bold, 27, WHITE)
		var verdict := "通过" if i == 0 else "碰撞峰值  %.2f cm" % (
				proof.scenarios[i].metrics.carriedBoxPenetrationMetres * 100)
		label(verdict, x+347, 108, bold, 20, color)
		var now := "未持物" if not lane.held else ("当前穿入  %.2f cm" % (lane.depth*100)
				if lane.depth > .00001 else "当前无重叠")
		label(now, x, 575, bold, 20, HIT if lane.depth > .00001 else WHITE)
	overlay.draw_rect(Rect2(44, 625, 1192, 4), Color("284458"))
	var play := 44. + frame*1192./59.
	overlay.draw_rect(Rect2(44, 625, play-44., 4), PASS)
	overlay.draw_circle(Vector2(44. + peak*1192./59., 627), 5, HIT)
	overlay.draw_circle(Vector2(play, 627), 7, WHITE)
	label("F %06.3f" % frame, 43, 678, mono, 23, WHITE)
	var distance := palm(0, frame).distance_to(palm(1, frame))
	var grip := "掌距 %.1f cm   /   53–71 cm" % (distance*100) if lanes[0].held else "掌距检查已通过"
	label("身体通过    ·    " + grip, 219, 677, regular, 19, PASS)
	label("道具随双掌中点平移，沿世界 Z 轴前移 30 cm，不模拟抓握或旋转", 640, 677, regular, 18, LIGHT)


func sample(t: float) -> float:
	var hold := ceili(peak*4)
	if t >= hold and t < hold+45:
		return peak
	return clampf((t-45 if t >= hold+45 else t)*.25, 0, 59)


func _process(delta: float) -> void:
	if not paused:
		pose(sample(tick))
		tick = fmod(tick+(1. if capture else delta*30.), TICKS)


func _input(event: InputEvent) -> void:
	if not event is InputEventKey or not event.pressed:
		return
	if event.keycode == KEY_SPACE:
		paused = not paused
	elif event.keycode in [KEY_LEFT, KEY_RIGHT, KEY_HOME]:
		var to := 0 if event.keycode == KEY_HOME else (
				ceili(frame)-1 if event.keycode == KEY_LEFT else floori(frame)+1)
		paused = true
		pose(clampi(to, 0, 59))
		tick = frame*4 + (45 if frame > peak else 0)


func verify() -> void:
	get_tree().quit(1)
	if proof.sourceFrames != 60 or proof.edges.size() != 25 or lanes.size() != 2 or peak < 2 or peak > 57:
		return
	var grip := 0.
	for t in range(2, 58):
		var distance := palm(0, t).distance_to(palm(1, t))
		grip = maxf(grip, absf(distance-proof.grip.distanceMetres))
	if absf(grip-proof.scenarios[0].metrics.gripErrorMetres) > .00001 or grip > proof.grip.toleranceMetres:
		push_error("Grip check disagrees with the palms of the source")
		return
	for i in TICKS:
		pose(sample(i))
		if lanes[0].depth > .00001 or lanes[1].depth > proof.scenarios[1].metrics.carriedBoxPenetrationMetres+.00001:
			push_error("Unexpected overlap at ", frame)
			return
	pose(peak)
	var measured: Dictionary = proof.scenarios[1].metrics
	if not lanes[1].overlaps[int(measured.carriedBoxObstacle)-1].visible or \
			absf(lanes[1].depth-measured.carriedBoxPenetrationMetres) > .00001:
		push_error("Recomputed door overlap does not match the CPU witness")
		return
	print("Independent check passed at ", frame, ", depth ", lanes[1].depth, " m, grip error ", grip, " m")
	get_tree().quit(0)
