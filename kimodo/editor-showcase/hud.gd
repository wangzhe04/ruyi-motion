extends Control

const WHITE := Color("f4f8fd")
const LIGHT := Color("aac3d8")
const DIM := Color("55778d")
const AQUA := Color("74efcf")
const GOLD := Color("ffb156")
const GLASS := Color(0.025, 0.062, 0.101, 0.89)
const LABELS := {"idle": "待机", "walk": "行走", "run": "跑步", "stop": "急停", "turn": "转身",
	"return": "回到待机", "end": "收势", "stroll": "慢步", "stride": "迈步"}
var stage
var regular := SystemFont.new()
var bold := SystemFont.new()
var mono := SystemFont.new()
var cuts: Array[int] = []
var sections: Array[Rect2] = []


func setup(host: Node) -> void:
	stage = host
	regular.font_names = PackedStringArray(["Segoe UI", "Microsoft YaHei UI", "Noto Sans CJK SC", "Arial"])
	bold.font_names = regular.font_names
	bold.font_weight = 680
	mono.font_names = PackedStringArray(["Cascadia Mono", "Consolas", "DejaVu Sans Mono"])
	cuts.append(0)
	for seam in stage.details.seams:
		cuts.append(roundi((seam.startFrame + seam.endFrame) / 2.0))
	cuts.append(stage.frames)
	for i in stage.details.names.size():
		var x: float = 48.0 + cuts[i] * 1184.0 / stage.frames
		var w: float = (cuts[i + 1] - cuts[i]) * 1184.0 / stage.frames
		sections.append(Rect2(x, 601, maxf(1.0, w - 3), 46))


func text_at(value: String, x: float, y: float, font: Font, points: int,
		color: Color, width := -1.0, align := HORIZONTAL_ALIGNMENT_LEFT) -> void:
	draw_string(font, Vector2(x, y), value, align, width, points, color)


func panel(rect: Rect2, color: Color, radius: int) -> void:
	var style := StyleBoxFlat.new()
	style.bg_color = color
	style.set_corner_radius_all(radius)
	draw_style_box(style, rect)


func mm(value) -> String:
	return "无数据" if value == null else "%.1f mm" % (value * 1000.)


func comparison(active: int) -> void:
	var rig: Dictionary = stage.details.clips[active].targetRig
	if not rig.has("comparison"):
		return
	var report: Dictionary = rig.comparison
	var hint := "Q    隐藏角色诊断" if stage.show_comparison else "Q    显示角色诊断"
	text_at(hint, 912, 111, regular, 15, LIGHT, 320, HORIZONTAL_ALIGNMENT_RIGHT)
	if not stage.show_comparison:
		return
	panel(Rect2(878, 139, 354, 386), GLASS, 12)
	var title := "角色诊断     /     单动作"
	if stage.details.has("footLockView"):
		title = "脚锁版   ·   L 切换至原版" if stage.details.get("footLockView", false) else "原版   ·   L 切换至脚锁版"
	text_at(title, 900, 176, bold, 20, WHITE)
	text_at("已回读 %d 帧     ·     估计支撑 %d 帧" % [report.framesChecked, report.supportFrames],
			900, 206, regular, 16, AQUA)
	var labels := ["手腕偏移 P95", "脚踝偏移 P95", "支撑高度偏差 P95", "源足漂移（按腿长缩放）", "目标足漂移"]
	var values := [report.wristOffsetP95Metres, report.ankleOffsetP95Metres, report.supportHeightP95Metres,
			report.scaledSourceDriftMetres, report.targetDriftMetres]
	for i in labels.size():
		text_at(labels[i], 900, 244 + i*33, regular, 16, LIGHT)
		text_at(mm(values[i]), 1094, 244 + i*33, regular, 17, WHITE, 115, HORIZONTAL_ALIGNMENT_RIGHT)
	var tip := "没有连续支撑，未计算漂移"
	if rig.rootMotion == "inPlace":
		tip = "原地播放，未计算地面漂移"
	elif report.targetDriftMetres != null:
		var parts := {"left-foot": "左踝", "right-foot": "右踝", "left-toes": "左脚趾", "right-toes": "右脚趾"}
		tip = "目标峰值     %s   ·   单动作第 %d 帧" % [parts[report.driftPeakJoint], report.driftPeakFrame]
	text_at(tip, 900, 416, bold, 16, GOLD)
	var lower := "偏移相对髋部，含身体比例差异"
	if rig.has("footLock") and rig.footLock.status == "applied":
		lower = "脚锁前后    %s  →  %s" % [mm(rig.footLock.beforeDriftMetres), mm(rig.footLock.afterDriftMetres)]
	elif rig.has("footLock"):
		lower = "保留原始关键帧"
	text_at(lower, 900, 461, regular, 16, AQUA)
	text_at("接触取自源动作，未测鞋底网格", 900, 492, regular, 16, LIGHT)


func _draw() -> void:
	if not stage or not stage.show_data:
		return
	var current: int = stage.frame
	var active := 0
	for i in sections.size():
		if current >= cuts[i]:
			active = i
	var action: String = stage.details.names[active]
	var normalized := action.to_lower()
	var caption: String = LABELS.get(normalized, action)
	var transitioning := false
	for seam in stage.details.seams:
		if current >= seam.startFrame and current < seam.endFrame:
			transitioning = true
	draw_set_transform(Vector2.ZERO, 0, size / Vector2(1280, 720))
	# Brand and playback information.
	for i in 3:
		var point := Vector2(48 + i * 8, 57)
		draw_line(point, point + Vector2(9, -16 - i * 4), AQUA, 4.2, true)
	text_at("Ruyi Motion", 88, 57, bold, 26, WHITE)
	panel(Rect2(250, 35, 48, 26), Color(0.13, 0.42, 0.42, 0.64), 5)
	text_at("2.0", 250, 54, mono, 16, AQUA, 48, HORIZONTAL_ALIGNMENT_CENTER)
	text_at("GODOT  4    /    NATIVE PLAYBACK", 906, 49, mono, 16, LIGHT, 326, HORIZONTAL_ALIGNMENT_RIGHT)
	text_at("%d joints    •    30 fps" % [int(stage.details.clips[0].targetRig.mapped)], 907, 77,
			regular, 16, WHITE, 325, HORIZONTAL_ALIGNMENT_RIGHT)
	comparison(active)

	# Motion label and measurements from the actual skeleton.
	text_at("ACTION    %02d   /   %02d" % [active + 1, sections.size()], 51, 208, mono, 16, AQUA)
	var caption_size := 50
	while caption_size > 22 and bold.get_string_size(caption, HORIZONTAL_ALIGNMENT_LEFT, -1, caption_size).x > 395:
		caption_size -= 2
	text_at(caption, 47, 273, bold, caption_size, WHITE, 395)
	if caption != action:
		text_at(action.to_upper(), 51, 308, mono, 19, LIGHT)
	if transitioning:
		panel(Rect2(48, 327, 91, 26), GOLD, 5)
		text_at("过渡区间", 48, 346, bold, 15, Color("132130"), 91, HORIZONTAL_ALIGNMENT_CENTER)
	if stage.details.get("loopAction", "") == action:
		var offset := 151 if transitioning else 48
		panel(Rect2(offset, 327, 91, 26), AQUA, 5)
		text_at("循环修复", offset, 346, bold, 15, Color("132130"), 91, HORIZONTAL_ALIGNMENT_CENTER)
	text_at("髋部水平速度", 51, 398, regular, 16, LIGHT)
	text_at("%4.2f" % stage.speed(0, current), 48, 442, mono, 36, WHITE)
	text_at("m/s", 148, 441, mono, 17, LIGHT)
	text_at("估计支撑", 51, 495, regular, 16, LIGHT)
	for i in 2:
		var c := AQUA if i == 0 else GOLD
		var x := 144 + i * 74
		var on: bool = stage.support[i].visible
		draw_circle(Vector2(x, 489), 5.2, c if on else DIM, true, -1, true)
		text_at("左脚" if i == 0 else "右脚", x + 13, 495, regular, 16, WHITE if on else LIGHT)

	# Clickable action strip, source overlaps and frame-accurate playhead.
	panel(Rect2(28, 578, 1224, 121), GLASS, 13)
	for i in sections.size():
		var rect := sections[i]
		panel(rect, Color("275d64") if active == i else Color("1c3445"), 6)
		var name: String = stage.details.names[i]
		if rect.size.x > 77:
			text_at("%02d   %s" % [i + 1, name.to_upper()], rect.position.x + 15, 630, bold, 15,
					AQUA if active == i else LIGHT, rect.size.x - 20)
		elif rect.size.x >= 20:
			text_at("%02d" % [i + 1], rect.position.x, 630, bold, 14,
					AQUA if active == i else LIGHT, rect.size.x, HORIZONTAL_ALIGNMENT_CENTER)
	for seam in stage.details.seams:
		var x: float = 48.0 + seam.startFrame * 1184.0 / stage.frames
		var w: float = (seam.endFrame - seam.startFrame) * 1184.0 / stage.frames
		draw_rect(Rect2(x, 593, w, 3), GOLD)
	var px: float = 48.0 + current * 1184.0 / (stage.frames - 1)
	draw_line(Vector2(px, 592), Vector2(px, 652), WHITE, 2, true)
	draw_circle(Vector2(px, 592), 4, WHITE, true, -1, true)
	text_at("播放中" if stage.playing else "已暂停", 48, 679, bold, 16, AQUA)
	text_at("%05.2f  /  %05.2f s" % [current / 30.0, (stage.frames - 1) / 30.0], 121, 679, mono, 16, WHITE)
	text_at("F %03d" % current, 310, 679, mono, 16, LIGHT)
	text_at("空格 播放 / 暂停     ← → 逐帧     右键拖动 旋转     D 隐藏信息", 515, 679,
			regular, 15, LIGHT, 716, HORIZONTAL_ALIGNMENT_RIGHT)


func _gui_input(event: InputEvent) -> void:
	if not stage or not stage.show_data:
		return
	if (event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT and event.pressed) or \
			(event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT):
		var pos: Vector2 = event.position * Vector2(1280, 720) / size
		if Rect2(48, 588, 1184, 67).has_point(pos):
			stage.go(roundi((pos.x - 48) * (stage.frames - 1) / 1184))
			accept_event()
