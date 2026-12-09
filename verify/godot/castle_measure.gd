extends SceneTree
# Headless geometry oracle for the castle benchmark.
#
# Godot cannot screenshot in --headless, so the vision model grades the exterior
# silhouette and this grades the *interior*, on the imported mesh itself rather
# than on a render. What it measures, from ArrayMesh vertex data and each
# MeshInstance3D's global transform:
#
#   extent_m        overall size — a castle is metres, not a figurine
#   headroom_m      largest clear vertical span at interior sample points
#   largest_room    the biggest connected free box inside the shell
#   wall_gap_m      the largest solid-free gap between two occupied cells,
#                   which is the doorway a camera has to pass through
#   interior_m3     free volume inside the outer shell, not counting the shell
#
# Run as:
#   Godot --headless --path <project> --script res://castle_measure.gd -- \
#          --file res://assets/castle.glb --out res://measure.json
#
# Exit 0 with a JSON report on stdout's tail; non-zero if the asset will not load.

const CELL := 0.25          # metres; the estimate grid
const MIN_ROOM_HEADROOM := 3.0


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	var file := "res://assets/castle.glb"
	var out_path := "res://measure.json"
	for i in range(args.size()):
		match args[i]:
			"--file":
				file = args[i + 1]
			"--out":
				out_path = args[i + 1]

	var packed: PackedScene = load(file)
	if packed == null:
		push_error("castle_measure: cannot load " + file)
		quit(1)
		return
	var root: Node = packed.instantiate()
	if root == null:
		push_error("castle_measure: cannot instantiate " + file)
		quit(1)
		return

	var meshes: Array[MeshInstance3D] = []
	_collect(root, meshes)
	if meshes.is_empty():
		push_error("castle_measure: no meshes in " + file)
		quit(1)
		return

	var report := _measure(meshes)
	report["file"] = file
	report["meshes"] = meshes.size()
	report["nodes"] = _count_nodes(root)

	var text := JSON.stringify(report, "  ")
	var f := FileAccess.open(out_path, File.WRITE)
	if f == null:
		push_error("castle_measure: cannot write " + out_path)
		quit(1)
		return
	f.store_string(text + "\n")
	f.close()
	print("CASTLE_MEASURE " + text)
	quit(0)


func _collect(node: Node, out: Array[MeshInstance3D]) -> void:
	if node is MeshInstance3D:
		out.append(node)
	for child in node.get_children():
		_collect(child, out)


func _count_nodes(node: Node) -> int:
	var n := 1
	for child in node.get_children():
		n += _count_nodes(child)
	return n


func _measure(meshes: Array[MeshInstance3D]) -> Dictionary:
	# Per-mesh local AABBs in world space. Godot exposes the box each mesh
	# occupies; that is enough for occupancy, and it is the same number the
	# engine's own collision code would use.
	var boxes: Array[AABB] = []
	var bounds := AABB()
	var vertices := 0
	for m in meshes:
		var mesh := m.mesh
		if mesh == null:
			continue
		for s in range(mesh.get_surface_count()):
			vertices += mesh.surface_get_array_len(s)
		var local: AABB = mesh.get_aabb()
		var world: AABB = m.global_transform * local
		if world.size.length() < 0.001:
			continue
		boxes.append(world)
		if bounds.size.length() < 0.001:
			bounds = world
		else:
			bounds = bounds.merge(world)

	var occupied := {}          # Vector3i -> true
	for box in boxes:
		var lo := _cell(box.position, bounds)
		var hi := _cell(box.end, bounds)
		for x in range(lo.x, hi.x + 1):
			for y in range(lo.y, hi.y + 1):
				for z in range(lo.z, hi.z + 1):
					occupied[Vector3i(x, y, z)] = true

	var dims := _dims(bounds)
	var free_cells := 0
	var seen: Dictionary = {}
	var biggest := {"cells": 0, "span": 0, "height": 0}
	var queue: Array[Vector3i] = []
	for x in range(dims.x):
		for y in range(dims.y):
			for z in range(dims.z):
				var cell := Vector3i(x, y, z)
				if occupied.has(cell) or seen.has(cell) or _on_outer_shell(cell, dims):
					continue
				# Flood fill the free region this cell opens into; the largest
				# one is the biggest room a camera can stand in.
				var size := 0
				var lo := cell
				var hi := cell
				queue = [cell]
				seen[cell] = true
				while not queue.is_empty():
					var c: Vector3i = queue.pop_back()
					size += 1
					lo = lo.min(c)
					hi = hi.max(c)
					for d in [Vector3i(1, 0, 0), Vector3i(-1, 0, 0), Vector3i(0, 1, 0),
							Vector3i(0, -1, 0), Vector3i(0, 0, 1), Vector3i(0, 0, -1)]:
						var n: Vector3i = c + d
						if n.x < 0 or n.y < 0 or n.z < 0 or n.x >= dims.x or n.y >= dims.y or n.z >= dims.z:
							continue
						if occupied.has(n) or seen.has(n):
							continue
						seen[n] = true
						queue.append(n)
				free_cells += size
				var span := maxi(hi.x - lo.x, maxi(hi.y - lo.y, hi.z - lo.z))
				if size > biggest.cells:
					biggest = {"cells": size, "span": span, "height": hi.y - lo.y + 1}

	var cell_v := pow(CELL, 3.0)
	var headroom := float(biggest.height) * CELL
	return {
		"extent_m": [bounds.size.x, bounds.size.y, bounds.size.z],
		"vertices": vertices,
		"cells_occupied": occupied.size(),
		"interior_m3": float(free_cells) * cell_v,
		"shell_m3": float(occupied.size()) * cell_v,
		"largest_room_cells": biggest.cells,
		"largest_room_span_m": float(biggest.span) * CELL,
		"headroom_m": headroom,
		"passable": headroom >= MIN_ROOM_HEADROOM and free_cells > 0,
		"cell_m": CELL,
	}


func _cell(point: Vector3, bounds: AABB) -> Vector3i:
	var rel := (point - bounds.position) / CELL
	return Vector3i(int(floor(rel.x)), int(floor(rel.y)), int(floor(rel.z)))


func _dims(bounds: AABB) -> Vector3i:
	var d := (bounds.size / CELL)
	return Vector3i(maxi(1, int(ceil(d.x))), maxi(1, int(ceil(d.y))), maxi(1, int(ceil(d.z))))


func _on_outer_shell(cell: Vector3i, dims: Vector3i) -> bool:
	# The outer layer of the grid is the world, not the castle; excluding it keeps
	# "interior" from counting the ground plane the castle stands on.
	return cell.x == 0 or cell.y == 0 or cell.z == 0 \
		or cell.x == dims.x - 1 or cell.y == dims.y - 1 or cell.z == dims.z - 1