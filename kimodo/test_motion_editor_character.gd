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
const WHITE := Color(0.91, 0.95, 0.99)
const BODY := Color(0.08, 0.65, 0.67)
const METAL := Color(0.09, 0.16, 0.24)
const GOLD := Color(1.0, 0.48, 0.10)
const VISOR := Color(0.027, 0.066, 0.12)


func bone(name: String, parent: String, delta: Vector3, bind := Basis.IDENTITY) -> void:
	var i := bones.get_bone_count()
	bones.add_bone(name)
	if parent != "":
		bones.set_bone_parent(i, bones.find_bone(parent))
	bones.set_bone_rest(i, Transform3D(bind, delta))


func append_shape(name: String, shape: PrimitiveMesh, offset: Transform3D, color: Color) -> void:
	var joint := bones.find_bone(name)
	var arrays := shape.get_mesh_arrays()
	var start := vertices.size()
	var rest := bones.get_bone_global_rest(joint)
	var frame := rest * offset
	var normal := frame.basis.inverse().transposed()
	for i in arrays[Mesh.ARRAY_VERTEX].size():
		vertices.append(frame * arrays[Mesh.ARRAY_VERTEX][i])
		normals.append((normal * arrays[Mesh.ARRAY_NORMAL][i]).normalized())
		colors.append(color)
		joints.append_array(PackedInt32Array([joint, 0, 0, 0]))
		weights.append_array(PackedFloat32Array([1.0, 0.0, 0.0, 0.0]))
	for i in arrays[Mesh.ARRAY_INDEX]:
		triangles.append(start + i)


func shell(name: String, at: Vector3, size: Vector3, color: Color) -> void:
	var sphere := SphereMesh.new()
	sphere.radial_segments = 16
	sphere.rings = 10
	sphere.radius = 0.5
	sphere.height = 1.0
	append_shape(name, sphere, Transform3D(Basis.from_scale(size), at), color)


func casing(name: String, start: Vector3, end: Vector3, r0: float, r1: float, color: Color) -> void:
	var cylinder := CylinderMesh.new()
	cylinder.radial_segments = 16
	cylinder.top_radius = r1
	cylinder.bottom_radius = r0
	cylinder.height = end.distance_to(start)
	var axis := Basis(Quaternion(Vector3.UP, (end - start).normalized()))
	append_shape(name, cylinder, Transform3D(axis, (start + end) * 0.5), color)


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
	shell("Hips", Vector3.ZERO, Vector3(0.34, 0.215, 0.235), WHITE)
	casing("Hips", Vector3(0, 0.047, 0), Vector3(0, 0.159, 0), 0.113, 0.1, METAL)
	casing("Spine", Vector3(0, -0.012, 0), Vector3(0, 0.184, 0), 0.108, 0.143, METAL)
	for y in [0.014, 0.067]:
		casing("Spine", Vector3(0, y, 0), Vector3(0, y + 0.025, 0), 0.118 + 0.16 * y, 0.123 + 0.16 * y, BODY)
	shell("Chest", Vector3(0, 0.119, 0), Vector3(0.446, 0.347, 0.274), WHITE)
	shell("Chest", Vector3(0, 0.149, 0.101), Vector3(0.286, 0.163, 0.095), METAL)
	casing("Chest", Vector3(0, 0.15, 0.14), Vector3(0, 0.15, 0.153), 0.035, 0.031, GOLD)
	casing("Neck", Vector3(0, -0.023, 0), Vector3(0, 0.095, 0), 0.071, 0.054, METAL)
	shell("Head", Vector3(0, 0.094, 0), Vector3(0.238, 0.262, 0.245), WHITE)
	shell("Head", Vector3(0, 0.108, 0.058), Vector3(0.237, 0.141, 0.172), VISOR)
	shell("Head", Vector3(0, 0.113, 0.13), Vector3(0.124, 0.017, 0.029), BODY)
	for side in ["Left", "Right"]:
		var s := 1.0 if side == "Left" else -1.0
		casing("Head", Vector3(s * 0.084, 0.095, 0), Vector3(s * 0.122, 0.095, 0), 0.048, 0.045, BODY)
		shell(side + "UpperLeg", Vector3.ZERO, Vector3.ONE * 0.179, METAL)
		casing(side + "UpperLeg", Vector3(0, -0.036, 0), Vector3(0, -0.429, 0.014), 0.092, 0.06, WHITE)
		casing(side + "UpperLeg", Vector3(0, -0.415, 0.014), Vector3(0, -0.479, 0.016), 0.063, 0.055, METAL)
		shell(side + "LowerLeg", Vector3.ZERO, Vector3.ONE * 0.145, METAL)
		casing(side + "LowerLeg", Vector3(s * 0.048, 0, 0), Vector3(s * 0.077, 0, 0), 0.036, 0.032, GOLD)
		casing(side + "LowerLeg", Vector3(0, -0.041, 0), Vector3(0, -0.367, -0.013), 0.074, 0.049, BODY)
		casing(side + "LowerLeg", Vector3(0, -0.282, -0.01), Vector3(0, -0.414, -0.015), 0.063, 0.048, WHITE)
		shell(side + "Foot", Vector3.ZERO, Vector3.ONE * 0.124, METAL)
		shell(side + "Foot", Vector3(0, -0.04, 0.068), Vector3(0.154, 0.133, 0.29), WHITE)
		shell(side + "Foot", Vector3(0, -0.083, 0.07), Vector3(0.153, 0.049, 0.286), METAL)
		shell(side + "Shoulder", Vector3(s * 0.13, 0, 0), Vector3(0.235, 0.155, 0.156), METAL)
		shell(side + "UpperArm", Vector3.ZERO, Vector3.ONE * 0.173, GOLD)
		casing(side + "UpperArm", Vector3(s * 0.049, 0, 0), Vector3(s * 0.283, 0, 0), 0.069, 0.047, WHITE)
		shell(side + "LowerArm", Vector3.ZERO, Vector3.ONE * 0.115, METAL)
		casing(side + "LowerArm", Vector3(s * 0.034, 0, 0), Vector3(s * 0.214, 0, 0), 0.069, 0.051, BODY)
		casing(side + "LowerArm", Vector3(s * 0.201, 0, 0), Vector3(s * 0.282, 0, 0), 0.054, 0.044, WHITE)
		shell(side + "Hand", Vector3(s * 0.053, 0, 0), Vector3(0.178, 0.098, 0.116), METAL)
		shell(side + "Hand", Vector3(s * 0.031, 0.022, 0.049), Vector3(0.078, 0.052, 0.06), METAL)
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
	mat.vertex_color_is_srgb = true
	mat.roughness = 0.47
	mat.metallic = 0.24
	mesh.surface_set_material(0, mat)
	var skin := Skin.new()
	for i in bones.get_bone_count():
		skin.add_bind(i, bones.get_bone_global_rest(i).affine_inverse())
	var instance := MeshInstance3D.new()
	instance.name = "OriginalMesh"
	instance.mesh = mesh
	instance.skin = skin
	# Older 4.x builds omit ".." when saving. Newer builds can load an
	# omitted path as empty, leaving an animated skeleton with a static mesh.
	# Resolve the same parent explicitly and verify the serialized resource.
	instance.skeleton = NodePath("../../CharacterRig")
	bones.add_child(instance)
	instance.owner = character
	var packed := PackedScene.new()
	var result := packed.pack(character) == OK and ResourceSaver.save(packed, "res://Walker.tscn") == OK
	character.free()
	if not result:
		return false
	var saved := ResourceLoader.load("res://Walker.tscn", "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
	if saved == null:
		return false
	var reloaded := saved.instantiate()
	var bound := reloaded.get_node("Body/CharacterRig/OriginalMesh") as MeshInstance3D
	var ok := bound.skin != null and bound.get_node_or_null(bound.skeleton) == bound.get_parent()
	reloaded.free()
	return ok


func _initialize() -> void:
	quit(1)
	if generate():
		quit(0)
