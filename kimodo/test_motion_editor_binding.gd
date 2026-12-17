extends SceneTree

# A Skeleton3D can keep animating even when the renderer no longer uses it.
# Require a live skin reference, in addition to testing the native pose tracks.
func _initialize() -> void:
	check.call_deferred()


func check() -> void:
	var walker := load("res://Walker.tscn").instantiate() as Node3D
	root.add_child(walker)
	var bones := walker.get_node("Body/CharacterRig") as Skeleton3D
	var mesh := bones.get_node("OriginalMesh") as MeshInstance3D
	bones.set_bone_pose_position(bones.find_bone("Hips"), Vector3(.3,1.1,0))
	bones.force_update_all_bone_transforms()
	await process_frame
	await process_frame
	if mesh.skin == null or mesh.get_node_or_null(mesh.skeleton) != bones or \
			mesh.get_skin_reference() == null or mesh.skin.get_bind_count() != bones.get_bone_count():
		push_error("Walker MeshInstance3D has no active skin binding to CharacterRig")
		quit(1)
		return
	print("Character skin binding verified ", bones.get_bone_count(), " bones")
	quit(0)
