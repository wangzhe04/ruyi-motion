extends Control

const WHITE := Color("f3f8ff")
const MUTED := Color("a7c3d7")
const INK := Color("0d1d2e")
const LINE := Color("294156")
const MINT := Color("60e6cb")
const PLOT := Rect2(78, 626, 652, 97)
var stage
var regular := SystemFont.new()
var bold := SystemFont.new()
var mono := SystemFont.new()


func setup(host: Node) -> void:
	stage = host
	regular.font_names = PackedStringArray(["Segoe UI", "Microsoft YaHei UI", "Noto Sans CJK SC", "Arial"])
	bold.font_names = regular.font_names
	bold.font_weight = 690
	mono.font_names = PackedStringArray(["Cascadia Mono", "Consolas", "DejaVu Sans Mono"])


func label(value: String, x: float, y: float, font: Font, points: int, tint: Color,
		width := -1., align := HORIZONTAL_ALIGNMENT_LEFT) -> void:
	draw_string(font, Vector2(x, y), value, align, width, points, tint)


func box(rect: Rect2, tint: Color, radius := 7) -> void:
	var background := StyleBoxFlat.new()
	background.bg_color = tint
	background.set_corner_radius_all(radius)
	draw_style_box(background, rect)


func heading() -> void:
	draw_rect(Rect2(0, 0, 1600, 98), INK)
	for i in 3:
		var p := Vector2(47 + i*9, 60)
		draw_line(p, p + Vector2(10, -18 - i*5), MINT, 5., true)
	label("Ruyi Motion", 92, 60, bold, 30, WHITE)
	label("2.0", 285, 59, mono, 22, MINT)
	draw_line(Vector2(355, 27), Vector2(355, 71), LINE, 2.)
	label("2 秒直行 2 米", 394, 61, bold, 34, WHITE)
	label("同一指令   /   逐帧试镜", 647, 57, regular, 21, MUTED)
	var state: String = ["原速", "峰值定格", "半速回看", "选片结果"][stage.phase] if stage.playing else "已暂停"
	box(Rect2(1034, 28, 124, 43), Color("1a414b"))
	label(state, 1034, 57, bold, 20, MINT, 124., HORIZONTAL_ALIGNMENT_CENTER)
	label("F %02d / 59" % stage.frame, 1190, 58, mono, 22, WHITE)
	label("剩余", 1368, 57, regular, 19, MUTED)
	var remaining: float = 0. if stage.phase == 3 else (60-stage.frame) / 30.
	label("%.2f s" % remaining, 1428, 61, mono, 31, WHITE)


func candidate(i: int) -> void:
	var clip: Dictionary = stage.scene_data.clips[i]
	var color: Color = stage.COLORS[i]
	var x := i*800
	var t: int = stage.frame
	var error: float = clip.errorMetres[t]*100.
	box(Rect2(x+40, 121, 60, 44), color)
	label("0%d" % (i+1), x+40, 152, mono, 26, INK, 60., HORIZONTAL_ALIGNMENT_CENTER)
	label("普通试镜首选" if not i else "逐帧验收首选", x+118, 153, bold, 24, WHITE)
	label("速度", x+384, 153, regular, 18, MUTED)
	label("%.2f" % clip.speed[t], x+433, 154, mono, 25, WHITE)
	label("m/s", x+501, 153, mono, 17, MUTED)
	label("误差", x+581, 153, regular, 18, MUTED)
	label("%5.2f" % error, x+629, 154, mono, 25, color)
	label("cm", x+717, 153, mono, 17, MUTED)
	for tick in [0, 2]:
		var origin: Vector3 = stage.starts[i] + Vector3(0., 0., float(tick))
		var p: Vector2 = stage.camera.unproject_position(origin) * Vector2(1600, 900) / size
		var k := -114. if tick == 0 else 98.
		label("%d m" % tick, p.x + k, p.y + 10, mono, 17, WHITE)
	var hip: Vector2 = stage.camera.unproject_position(stage.hip(i)) * Vector2(1600, 900) / size
	draw_line(hip-Vector2(57, 0), hip, color, 2., true)
	draw_circle(hip, 6., INK, true, -1., true)
	draw_circle(hip, 4., color, true, -1., true)
	box(Rect2(hip.x-191., hip.y-19., 138., 38.), Color(.03,.08,.13,.84))
	label("Z %5.1f cm" % (clip.xz[t][1]*100.), hip.x-191., hip.y+6., mono, 18, color, 138.,
			HORIZONTAL_ALIGNMENT_CENTER)

	# Error magnitude is measured in XZ at the exact source key. Both panels share one scale.
	label("位置误差峰值", x+48, 596, regular, 20, MUTED)
	label("%.2f cm" % (clip.peakMetres*100.), x+199, 598, mono, 26, color)
	label("F%02d" % clip.peakFrame, x+350, 596, mono, 20, WHITE)
	label("超限  %d / 60 帧" % clip.excessFrames, x+507, 596, bold, 20, color, 227., HORIZONTAL_ALIGNMENT_RIGHT)
	var base := Vector2(PLOT.position.x+x, PLOT.end.y)
	var limit := base.y - PLOT.size.y / 3.
	draw_rect(Rect2(base.x, limit, PLOT.size.x, base.y-limit), Color(.27,.87,.76,.045))
	draw_line(base, base+Vector2(PLOT.size.x, 0), LINE, 1.)
	draw_dashed_line(Vector2(base.x, limit), Vector2(base.x+PLOT.size.x, limit), Color("8aa5b9"), 1.5, 6.)
	label("10", x+39, limit+6, mono, 16, MUTED)
	label("0", x+48, base.y+4, mono, 16, MUTED)
	var points := PackedVector2Array()
	for n in 60:
		points.append(base + Vector2(PLOT.size.x*n/59., -PLOT.size.y*clip.errorMetres[n]/.30))
	draw_polyline(points, color, 3.5, true)
	var peak: Vector2 = points[clip.peakFrame]
	draw_circle(peak, 6., INK)
	draw_circle(peak, 6., color, false, 2.5, true)
	var dot: Vector2 = points[t]
	draw_line(Vector2(dot.x, PLOT.position.y), Vector2(dot.x, base.y+4), WHITE, 1.75, true)
	draw_circle(dot, 6., WHITE, true, -1., true)
	label("F00", base.x, 752, mono, 16, MUTED)
	label("虚线   10 cm 容差", x+308, 752, regular, 16, MUTED)
	label("F59", base.x+PLOT.size.x-30, 752, mono, 16, MUTED)


func conclusion() -> void:
	var a: Dictionary = stage.scene_data.clips[0]
	var b: Dictionary = stage.scene_data.clips[1]
	var peak: int = a.peakFrame
	var mode: int = stage.phase
	if not stage.playing:
		mode = 1 if stage.frame == peak else 0
	var text: String
	match mode:
		1:
			text = "第 %d 帧应到 %.1f cm，01 到达 %.1f cm，02 到达 %.1f cm。" % [
					peak, 200.*peak/59., a.xz[peak][1]*100., b.xz[peak][1]*100.]
		2:
			text = "起步后 0.20 秒内，01 的平均速度为 %.2f m/s，02 为 %.2f m/s。" % [a.startSpeed, b.startSpeed]
		3:
			text = "改选 02 号。全程 %d 帧误差均在 10 cm 内，复用原片，无需重新生成。" % (60-b.excessFrames)
		_:
			text = "只看起点和终点，两段都合格。逐帧对齐时间后，01 有 %d 帧超限。" % a.excessFrames
	draw_line(Vector2(48, 775), Vector2(1552, 775), LINE, 1.5)
	label(text, 48, 823, bold, 26, WHITE)
	label("XZ 根轨迹     /     每帧按直线匀速插值     ·     30 fps", 48, 866, regular, 18, MUTED)
	draw_circle(Vector2(1156, 816), 9., WHITE, false, 2.5, true)
	label("目标位置", 1177, 823, regular, 19, WHITE)
	draw_circle(Vector2(1338, 816), 6., stage.COLORS[0])
	draw_circle(Vector2(1355, 816), 6., stage.COLORS[1])
	label("实测位置", 1375, 823, regular, 19, WHITE)
	label("空格  暂停    ·    ← →  逐帧    ·    1 / 2  跳到峰值", 920, 866, regular, 18, MUTED, 632.,
			HORIZONTAL_ALIGNMENT_RIGHT)


func _draw() -> void:
	if not stage:
		return
	draw_set_transform(Vector2.ZERO, 0., size / Vector2(1600, 900))
	heading()
	draw_rect(Rect2(0, 98, 1600, 87), Color(.04,.09,.15,.57))
	draw_rect(Rect2(0, 548, 1600, 352), INK)
	draw_line(Vector2(800, 113), Vector2(800, 755), Color(.58, .73, .85, .24), 2.)
	for i in 2:
		candidate(i)
	conclusion()


func _gui_input(event: InputEvent) -> void:
	if not stage:
		return
	if (event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT and event.pressed) or \
			(event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT):
		var p: Vector2 = event.position * Vector2(1600., 900.) / size
		p.x = fposmod(p.x, 800.)
		if PLOT.grow(10.).has_point(p):
			stage.go(roundi((p.x-PLOT.position.x)*59./PLOT.size.x))
			accept_event()
