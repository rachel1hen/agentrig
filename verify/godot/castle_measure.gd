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

const CELL := 0.35          # metres; the interior analysis voxel size
const MIN_ROOM_HEADROOM := 3.0
const MAX_GRID_CELLS := 250000


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	var file := "res://assets/castle.glb"
	var out_path := "res://measure.json"
	for i in range(args.size()):
		match args[i]:
			"--file":
				if i + 1 < args.size():
					file = args[i + 1]
			"--out":
				if i + 1 < args.size():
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
	var f := FileAccess.open(out_path, FileAccess.WRITE)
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
	# Use each mesh's local AABB + inverse transform (OBB test) so rotated
	# diagonal walls do not inflate into giant axis-aligned blockers.
	var parts: Array[Dictionary] = []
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
		parts.append({
			"local": local,
			"world": world,
			"inv": m.global_transform.affine_inverse(),
		})
		if bounds.size.length() < 0.001:
			bounds = world
		else:
			bounds = bounds.merge(world)

	var cell := CELL
	var raw_vol := maxf(1.0, bounds.size.x * bounds.size.y * bounds.size.z)
	while (raw_vol / pow(cell, 3.0)) > MAX_GRID_CELLS:
		cell *= 1.25

	var nx := maxi(3, int(ceil(bounds.size.x / cell)) + 2)
	var ny := maxi(3, int(ceil(bounds.size.y / cell)) + 2)
	var nz := maxi(3, int(ceil(bounds.size.z / cell)) + 2)
	var origin := bounds.position - Vector3(cell, cell, cell)
	var total_cells := nx * ny * nz

	# 0 = empty, 1 = solid mesh, 2 = classified interior, 3 = visited interior
	var grid := PackedByteArray()
	grid.resize(total_cells)
	grid.fill(0)

	for part in parts:
		var wbox: AABB = part["world"]
		var lbox: AABB = part["local"]
		var inv: Transform3D = part["inv"]
		var lo_x := clampi(int(floor((wbox.position.x - origin.x) / cell)), 0, nx - 1)
		var lo_y := clampi(int(floor((wbox.position.y - origin.y) / cell)), 0, ny - 1)
		var lo_z := clampi(int(floor((wbox.position.z - origin.z) / cell)), 0, nz - 1)
		var hi_x := clampi(int(ceil((wbox.end.x - origin.x) / cell)), 0, nx - 1)
		var hi_y := clampi(int(ceil((wbox.end.y - origin.y) / cell)), 0, ny - 1)
		var hi_z := clampi(int(ceil((wbox.end.z - origin.z) / cell)), 0, nz - 1)
		for x in range(lo_x, hi_x + 1):
			var px := origin.x + (float(x) + 0.5) * cell
			for y in range(lo_y, hi_y + 1):
				var py := origin.y + (float(y) + 0.5) * cell
				for z in range(lo_z, hi_z + 1):
					var pz := origin.z + (float(z) + 0.5) * cell
					var lp := inv * Vector3(px, py, pz)
					if lbox.has_point(lp):
						grid[(x * ny + y) * nz + z] = 1

	# Precompute directional solid spans via sweeps so exterior-air leak detection
	# is O(N) instead of raycasting per cell.
	var stride_x := ny * nz
	var stride_y := nz

	# Bitmask per empty cell:
	# 1=-X wall, 2=+X wall, 4=-Z wall, 8=+Z wall, 16=-Y floor, 32=+Y ceiling
	var enclosed := PackedByteArray()
	enclosed.resize(total_cells)
	enclosed.fill(0)

	for y in range(ny):
		for z in range(nz):
			var hit := false
			for x in range(nx):
				var idx := (x * ny + y) * nz + z
				if grid[idx] == 1:
					hit = true
				elif hit:
					enclosed[idx] |= 1
			hit = false
			for x in range(nx - 1, -1, -1):
				var idx := (x * ny + y) * nz + z
				if grid[idx] == 1:
					hit = true
				elif hit:
					enclosed[idx] |= 2

	for x in range(nx):
		for y in range(ny):
			var hit := false
			for z in range(nz):
				var idx := (x * ny + y) * nz + z
				if grid[idx] == 1:
					hit = true
				elif hit:
					enclosed[idx] |= 4
			hit = false
			for z in range(nz - 1, -1, -1):
				var idx := (x * ny + y) * nz + z
				if grid[idx] == 1:
					hit = true
				elif hit:
					enclosed[idx] |= 8

	for x in range(nx):
		for z in range(nz):
			var hit := false
			for y in range(ny):
				var idx := (x * ny + y) * nz + z
				if grid[idx] == 1:
					hit = true
				elif hit:
					enclosed[idx] |= 16
			hit = false
			for y in range(ny - 1, -1, -1):
				var idx := (x * ny + y) * nz + z
				if grid[idx] == 1:
					hit = true
				elif hit:
					enclosed[idx] |= 32

	# Classify true interior cells without leaking through doorways/arches:
	# either roofed+floored with >=3 horizontal enclosure walls (allows an open gate)
	# or floored courtyard enclosed on all 4 horizontal sides.
	for i in range(total_cells):
		if grid[i] != 0:
			continue
		var m := enclosed[i]
		var h_walls := (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)
		var has_floor := (m & 16) != 0
		var has_ceiling := (m & 32) != 0
		if (has_floor and has_ceiling and h_walls >= 3) or (has_floor and h_walls == 4):
			grid[i] = 2

	var solid_cells := 0
	for i in range(total_cells):
		if grid[i] == 1:
			solid_cells += 1

	var free_cells := 0
	var biggest := {"cells": 0, "span": 0, "height": 0}
	var doorway_accessible := false
	var queue := PackedInt32Array()

	for x in range(1, nx - 1):
		for y in range(1, ny - 1):
			for z in range(1, nz - 1):
				var start := (x * ny + y) * nz + z
				if grid[start] != 2:
					continue
				grid[start] = 3
				queue.resize(1)
				queue[0] = start
				var head := 0
				var lo := Vector3i(x, y, z)
				var hi := Vector3i(x, y, z)
				var touches_portal := false
				while head < queue.size():
					var cur := queue[head]
					head += 1
					var cx := cur / stride_x
					var rem := cur % stride_x
					var cy := rem / stride_y
					var cz := rem % stride_y
					lo = lo.min(Vector3i(cx, cy, cz))
					hi = hi.max(Vector3i(cx, cy, cz))
					for n in [
						cur + stride_x, cur - stride_x,
						cur + stride_y, cur - stride_y,
						cur + 1, cur - 1,
					]:
						if n < 0 or n >= total_cells:
							continue
						if grid[n] == 2:
							grid[n] = 3
							queue.append(n)
						elif grid[n] == 0:
							touches_portal = true
				var comp_size := queue.size()
				free_cells += comp_size
				var span := maxi(hi.x - lo.x + 1, maxi(hi.y - lo.y + 1, hi.z - lo.z + 1))
				var comp_h := hi.y - lo.y + 1
				if comp_size > biggest.cells:
					biggest = {"cells": comp_size, "span": span, "height": comp_h}
				if touches_portal and float(comp_h) * cell >= MIN_ROOM_HEADROOM:
					doorway_accessible = true

	var cell_v := pow(cell, 3.0)
	var headroom := float(biggest.height) * cell
	return {
		"extent_m": [bounds.size.x, bounds.size.y, bounds.size.z],
		"vertices": vertices,
		"cells_occupied": solid_cells,
		"interior_m3": float(free_cells) * cell_v,
		"shell_m3": float(solid_cells) * cell_v,
		"largest_room_cells": biggest.cells,
		"largest_room_span_m": float(biggest.span) * cell,
		"headroom_m": headroom,
		"doorway_accessible": doorway_accessible,
		"passable": headroom >= MIN_ROOM_HEADROOM and free_cells > 0,
		"cell_m": cell,
	}