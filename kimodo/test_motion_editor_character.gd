# Disposable test fixture. An existing A-pose character with a mesh, skin, helper bones
# and non-identity bind orientations, created before the local project grant.
extends SceneTree

var character := Node3D.new()
var bones := Skeleton3D.new()
var vertices := PackedVector3Array()
var normals := PackedVector3Array()
var colors := PackedColorArray()
var joints := PackedInt32Array()
var weights := PackedFloat32Array()
var triangles := PackedInt32Array()
const BODY := Color(0.03, 0.43, 0.53)
const METAL := Color(0.11, 0.16, 0.26)
const GOLD := Color(0.98, 0.47, 0.10)


func bone(name: String, parent: String, delta: Vector3, bind := Basis.IDENTITY) -> void:
	var i := bones.get_bone_count()
	bones.add_bone(name)
	if parent != "":
		bones.set_bone_parent(i, bones.find_bone(parent))
	bones.set_bone_rest(i, Transform3D(bind, delta))


func segment(name: String, tip: Vector3, size: Vector3, color: Color) -> void:
	var joint := bones.find_bone(name)
	var box := BoxMesh.new()
	box.size = size
	var arrays := box.get_mesh_arrays()
	var start := vertices.size()
	var rest := bones.get_bone_global_rest(joint)
	var axis := Vector3.UP
	if abs(tip.normalized().dot(Vector3.UP)) > 0.97:
		axis = Vector3.FORWARD
	var frame := rest * Transform3D(Basis.looking_at(tip, axis), tip * 0.5)
	for i in arrays[Mesh.ARRAY_VERTEX].size():
		vertices.append(frame * arrays[Mesh.ARRAY_VERTEX][i])
		normals.append(frame.basis * arrays[Mesh.ARRAY_NORMAL][i])
		colors.append(color)
		joints.append_array(PackedInt32Array([joint, 0, 0, 0]))
		weights.append_array(PackedFloat32Array([1.0, 0.0, 0.0, 0.0]))
	for i in arrays[Mesh.ARRAY_INDEX]:
		triangles.append(start + i)


func generate() -> bool:
	if FileAccess.file_exists("res://Walker.tscn"):
		return false
	character.name = "Walker"
	var body := Node3D.new()
	body.name = "Body"
	character.add_child(body)
	body.owner = character
	bones.name = "CharacterRig"
	body.add_child(bones)
	bones.owner = character
	bone("RigRoot", "", Vector3.ZERO, Basis(Vector3.UP, 0.24))
	bone("Hips", "RigRoot", Vector3(0, 1.12, 0))
	bone("Spine", "Hips", Vector3(0, 0.15, 0))
	bone("Chest", "Spine", Vector3(0, 0.16, 0))
	bone("Neck", "Chest", Vector3(0, 0.27, 0))
	bone("Head", "Neck", Vector3(0, 0.1, 0))
	for side in ["Left", "Right"]:
		var s := 1.0 if side == "Left" else -1.0
		bone(side + "UpperLeg", "Hips", Vector3(s * 0.107, -0.058, 0))
		bone(side + "LowerLeg", side + "UpperLeg", Vector3(0, -0.5, 0.016))
		bone(side + "Foot", side + "LowerLeg", Vector3(0, -0.46, -0.016))
		bone(side + "Toes", side + "Foot", Vector3(0, -0.056, 0.17))
		bone(side + "Shoulder", "Chest", Vector3(s * 0.058, 0.187, 0))
		bone(side + "UpperArm", side + "Shoulder", Vector3(s * 0.17, 0, 0), Basis(Vector3.BACK, -s * 0.61))
		bone(side + "ArmTwist", side + "UpperArm", Vector3(s * 0.16, 0, 0))
		bone(side + "LowerArm", side + "ArmTwist", Vector3(s * 0.17, 0, 0))
		bone(side + "Hand", side + "LowerArm", Vector3(s * 0.3, 0, 0))
	bones.reset_bone_poses()
	bones.force_update_all_bone_transforms()
	segment("Hips", Vector3(0, 0.04, 0), Vector3(0.31, 0.2, 0.19), METAL)
	segment("Spine", Vector3(0, 0.12, 0), Vector3(0.27, 0.165, 0.21), BODY)
	segment("Chest", Vector3(0, 0.113, 0), Vector3(0.39, 0.22, 0.25), BODY)
	segment("Neck", Vector3(0, 0.068, 0), Vector3(0.105, 0.1, 0.135), METAL)
	segment("Head", Vector3(0, 0.10, 0), Vector3(0.212, 0.201, 0.22), GOLD)
	segment("Head", Vector3(0, 0.246, 0.209), Vector3(0.172, 0.05, 0.054), METAL)
	for side in ["Left", "Right"]:
		var s := 1.0 if side == "Left" else -1.0
		segment(side + "UpperLeg", Vector3(0, -0.5, 0.016), Vector3(0.144, 0.155, 0.46), METAL)
		segment(side + "LowerLeg", Vector3(0, -0.46, -0.016), Vector3(0.117, 0.126, 0.425), BODY)
		segment(side + "Foot", Vector3(0, -0.082, 0.114), Vector3(0.13, 0.107, 0.214), METAL)
		segment(side + "UpperArm", Vector3(s * 0.33, 0, 0), Vector3(0.118, 0.138, 0.313), GOLD)
		segment(side + "LowerArm", Vector3(s * 0.3, 0, 0), Vector3(0.101, 0.116, 0.29), BODY)
		segment(side + "Hand", Vector3(s * 0.13, 0, 0), Vector3(0.096, 0.117, 0.135), METAL)
	var mesh := ArrayMesh.new()
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = vertices
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_BONES] = joints
	arrays[Mesh.ARRAY_WEIGHTS] = weights
	arrays[Mesh.ARRAY_INDEX] = triangles
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mesh.surface_set_material(0, mat)
	var skin := Skin.new()
	for i in bones.get_bone_count():
		skin.add_bind(i, bones.get_bone_global_rest(i).affine_inverse())
	var instance := MeshInstance3D.new()
	instance.name = "OriginalMesh"
	instance.mesh = mesh
	instance.skin = skin
	instance.skeleton = NodePath("..")
	bones.add_child(instance)
	instance.owner = character
	var packed := PackedScene.new()
	var result := packed.pack(character) == OK and ResourceSaver.save(packed, "res://Walker.tscn") == OK
	character.free()
	return result


func _initialize() -> void:
	quit(1)
	if generate():
		quit(0)
