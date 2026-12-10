extends SceneTree
# Headless scene load & instantiation sanity check for exported Godot recipes.
#
# Run as:
#   godot --headless --path <project> --script res://verify_import.gd -- res://<kind>.godot.tscn


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.is_empty():
		push_error("verify_import: expected scene path after '--'")
		quit(1)
		return

	var scene_path := args[0]
	var packed: PackedScene = load(scene_path)
	if packed == null:
		push_error("verify_import: failed loading PackedScene " + scene_path)
		quit(1)
		return

	var root: Node = packed.instantiate()
	if root == null:
		push_error("verify_import: failed instantiating " + scene_path)
		quit(1)
		return

	var counts := {"meshes": 0, "surfaces": 0, "anim_players": 0, "anims": 0}
	_walk(root, counts)

	if counts["meshes"] < 1 or counts["surfaces"] < 1:
		push_error("verify_import: no valid MeshInstance3D surfaces in " + scene_path)
		root.free()
		quit(1)
		return

	if counts["anim_players"] > 0 and counts["anims"] < 1:
		push_error("verify_import: AnimationPlayer has 0 animations in " + scene_path)
		root.free()
		quit(1)
		return

	print(
		"GODOT_SCENE_OK path=%s meshes=%d surfaces=%d anim_players=%d anims=%d" % [
			scene_path,
			counts["meshes"],
			counts["surfaces"],
			counts["anim_players"],
			counts["anims"],
		]
	)
	root.free()
	quit(0)


func _walk(node: Node, counts: Dictionary) -> void:
	if node is MeshInstance3D:
		var mi := node as MeshInstance3D
		if mi.mesh != null:
			counts["meshes"] += 1
			counts["surfaces"] += mi.mesh.get_surface_count()
	elif node is AnimationPlayer:
		var ap := node as AnimationPlayer
		counts["anim_players"] += 1
		counts["anims"] += ap.get_animation_list().size()

	for child in node.get_children():
		_walk(child, counts)
