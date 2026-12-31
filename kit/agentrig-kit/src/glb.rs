use crate::blueprint::Blueprint;
use crate::geom::{compute_tangents, polish_mesh_attributes, MeshData};
use crate::pbr::BakedPbr;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const GLB_MAGIC: u32 = 0x46546C67;
const CHUNK_JSON: u32 = 0x4E4F534A;
const CHUNK_BIN: u32 = 0x004E4942;

#[derive(Debug, Clone)]
pub struct GlbDoc {
    pub doc: Value,
    pub bin: Vec<u8>,
    pub trailing: Vec<(u32, Vec<u8>)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SculptSummary {
    pub out_path: String,
    pub asset_name: String,
    pub category: String,
    pub mesh_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub material_count: usize,
    pub texture_count: usize,
    pub glb_bytes: usize,
    pub bounds_zup_min: [f32; 3],
    pub bounds_zup_max: [f32; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct PolishSummary {
    pub file: String,
    pub out_path: String,
    pub meshes_polished: usize,
    pub vertices: usize,
    pub triangles_in: usize,
    pub triangles_out: usize,
    pub degenerates_removed: usize,
    pub taubin_passes: u8,
    pub sharpen: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraftSummary {
    pub file: String,
    pub grafted_meshes: usize,
    pub exact_matched: usize,
    pub reindexed_meshes: usize,
    pub spatial_transferred: usize,
    pub triplanar_fallbacks: usize,
    pub rejected_mismatches: usize,
    pub textures: usize,
    pub images: usize,
}

/// Convert AgentRig RH Z-up `(x, y, z)` to glTF RH Y-up `(x, z, -y)`.
#[inline]
pub fn zup_to_yup(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Convert glTF RH Y-up `(x, y, z)` back to AgentRig RH Z-up `(x, -z, y)`.
#[inline]
pub fn yup_to_zup(v: [f32; 3]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}

pub fn load_glb(path: &Path) -> Result<GlbDoc, String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    parse_glb_bytes(&data, &path.display().to_string())
}

pub fn parse_glb_bytes(data: &[u8], label: &str) -> Result<GlbDoc, String> {
    if data.len() < 20 {
        return Err(format!("{}: GLB too short ({} bytes)", label, data.len()));
    }
    let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if magic != GLB_MAGIC || version != 2 {
        return Err(format!("{}: invalid GLB header (magic={:#x}, version={})", label, magic, version));
    }

    let mut off = 12usize;
    let mut doc: Option<Value> = None;
    let mut bin: Vec<u8> = Vec::new();
    let mut trailing: Vec<(u32, Vec<u8>)> = Vec::new();

    while off + 8 <= data.len() {
        let clen = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as usize;
        let ctype = u32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
        off += 8;
        if off + clen > data.len() {
            return Err(format!("{}: truncated GLB chunk at offset {}", label, off));
        }
        let payload = &data[off..off + clen];
        match ctype {
            CHUNK_JSON => {
                let s = std::str::from_utf8(payload)
                    .map_err(|e| format!("{}: JSON chunk not UTF-8: {}", label, e))?;
                let parsed: Value = serde_json::from_str(s.trim_end_matches([' ', '\0']))
                    .map_err(|e| format!("{}: invalid JSON chunk: {}", label, e))?;
                doc = Some(parsed);
            }
            CHUNK_BIN => {
                bin = payload.to_vec();
            }
            other => {
                trailing.push((other, payload.to_vec()));
            }
        }
        off += clen;
    }

    let doc = doc.ok_or_else(|| format!("{}: missing JSON chunk", label))?;
    Ok(GlbDoc { doc, bin, trailing })
}

pub fn write_glb(path: &Path, doc: &Value, bin: &[u8], trailing: &[(u32, Vec<u8>)]) -> Result<usize, String> {
    let mut json_bytes = serde_json::to_vec(doc).map_err(|e| format!("JSON serialize error: {}", e))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while bin_padded.len() % 4 != 0 {
        bin_padded.push(0);
    }

    let mut total_len = 12usize + 8 + json_bytes.len() + 8 + bin_padded.len();
    for (_, payload) in trailing {
        total_len += 8 + payload.len();
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin_padded);

    for (ctype, payload) in trailing {
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&ctype.to_le_bytes());
        out.extend_from_slice(payload);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir {}: {}", parent.display(), e))?;
        }
    }
    fs::write(path, &out).map_err(|e| format!("failed to write {}: {}", path.display(), e))?;
    Ok(out.len())
}

struct BinBuilder {
    buf: Vec<u8>,
    buffer_views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            buffer_views: Vec::new(),
            accessors: Vec::new(),
        }
    }

    fn align4(&mut self) {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
    }

    fn push_bytes(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.align4();
        let off = self.buf.len();
        self.buf.extend_from_slice(data);
        let mut bv = Map::new();
        bv.insert("buffer".into(), json!(0));
        bv.insert("byteOffset".into(), json!(off));
        bv.insert("byteLength".into(), json!(data.len()));
        if let Some(t) = target {
            bv.insert("target".into(), json!(t));
        }
        let idx = self.buffer_views.len();
        self.buffer_views.push(Value::Object(bv));
        idx
    }

    fn push_f32_vec2(&mut self, data: &[[f32; 2]]) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 8);
        for v in data {
            raw.extend_from_slice(&v[0].to_le_bytes());
            raw.extend_from_slice(&v[1].to_le_bytes());
        }
        let bv = self.push_bytes(&raw, Some(34962));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5126,
            "count": data.len(),
            "type": "VEC2"
        }));
        idx
    }

    fn push_f32_vec3(&mut self, data: &[[f32; 3]], minmax: bool) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 12);
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for v in data {
            raw.extend_from_slice(&v[0].to_le_bytes());
            raw.extend_from_slice(&v[1].to_le_bytes());
            raw.extend_from_slice(&v[2].to_le_bytes());
            if minmax {
                for k in 0..3 {
                    if v[k] < mn[k] {
                        mn[k] = v[k];
                    }
                    if v[k] > mx[k] {
                        mx[k] = v[k];
                    }
                }
            }
        }
        let bv = self.push_bytes(&raw, Some(34962));
        let mut acc = Map::new();
        acc.insert("bufferView".into(), json!(bv));
        acc.insert("componentType".into(), json!(5126));
        acc.insert("count".into(), json!(data.len()));
        acc.insert("type".into(), json!("VEC3"));
        if minmax && !data.is_empty() {
            acc.insert("min".into(), json!([mn[0], mn[1], mn[2]]));
            acc.insert("max".into(), json!([mx[0], mx[1], mx[2]]));
        }
        let idx = self.accessors.len();
        self.accessors.push(Value::Object(acc));
        idx
    }

    fn push_f32_vec4(&mut self, data: &[[f32; 4]]) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 16);
        for v in data {
            raw.extend_from_slice(&v[0].to_le_bytes());
            raw.extend_from_slice(&v[1].to_le_bytes());
            raw.extend_from_slice(&v[2].to_le_bytes());
            raw.extend_from_slice(&v[3].to_le_bytes());
        }
        let bv = self.push_bytes(&raw, Some(34962));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5126,
            "count": data.len(),
            "type": "VEC4"
        }));
        idx
    }

    fn push_u32_indices(&mut self, data: &[u32]) -> usize {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &i in data {
            raw.extend_from_slice(&i.to_le_bytes());
        }
        let bv = self.push_bytes(&raw, Some(34963));
        let idx = self.accessors.len();
        self.accessors.push(json!({
            "bufferView": bv,
            "componentType": 5125,
            "count": data.len(),
            "type": "SCALAR"
        }));
        idx
    }
}

/// Write sculpted Z-up meshes and baked PBR materials into a glTF 2.0 RH Y-up `.glb`.
pub fn write_sculpted_glb(
    path: &Path,
    bp: &Blueprint,
    meshes: &[MeshData],
    baked: &HashMap<String, BakedPbr>,
) -> Result<SculptSummary, String> {
    let mut bin_b = BinBuilder::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let samplers = vec![json!({
        "magFilter": 9729,
        "minFilter": 9987,
        "wrapS": 10497,
        "wrapT": 10497
    })];

    let mut add_png = |png: &[u8], bin_b: &mut BinBuilder| -> usize {
        let bv = bin_b.push_bytes(png, None);
        let img_idx = images.len();
        images.push(json!({
            "bufferView": bv,
            "mimeType": "image/png"
        }));
        let tex_idx = textures.len();
        textures.push(json!({
            "sampler": 0,
            "source": img_idx
        }));
        tex_idx
    };

    let mut mat_map: HashMap<String, usize> = HashMap::new();
    let mut materials: Vec<Value> = Vec::new();

    for m in meshes {
        if mat_map.contains_key(&m.material) {
            continue;
        }
        let mat_idx = materials.len();
        if let Some(pbr) = baked.get(&m.material) {
            let bc_tex = add_png(&pbr.base_color_png, &mut bin_b);
            let mr_tex = add_png(&pbr.mr_png, &mut bin_b);
            let nrm_tex = add_png(&pbr.normal_png, &mut bin_b);
            let mut mat_obj = Map::new();
            mat_obj.insert("name".into(), json!(pbr.name));
            mat_obj.insert(
                "pbrMetallicRoughness".into(),
                json!({
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "baseColorTexture": { "index": bc_tex },
                    "metallicRoughnessTexture": { "index": mr_tex }
                }),
            );
            mat_obj.insert("normalTexture".into(), json!({ "index": nrm_tex }));
            mat_obj.insert("occlusionTexture".into(), json!({ "index": mr_tex, "strength": 0.78 }));
            if let Some(em) = pbr.emissive {
                if em[0].abs() > 1e-6 || em[1].abs() > 1e-6 || em[2].abs() > 1e-6 {
                    mat_obj.insert("emissiveFactor".into(), json!([em[0], em[1], em[2]]));
                }
            }
            if pbr.double_sided {
                mat_obj.insert("doubleSided".into(), json!(true));
            }
            materials.push(Value::Object(mat_obj));
        } else {
            materials.push(json!({
                "name": m.material,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.7, 0.7, 0.7, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.6
                }
            }));
        }
        mat_map.insert(m.material.clone(), mat_idx);
    }

    let mut nodes: Vec<Value> = Vec::with_capacity(meshes.len() + 1);
    let mut child_indices: Vec<usize> = Vec::with_capacity(meshes.len());
    let mut gltf_meshes: Vec<Value> = Vec::with_capacity(meshes.len());

    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];

    nodes.push(json!({
        "name": bp.asset.name,
        "children": []
    }));

    for m in meshes {
        total_verts += m.positions.len();
        total_tris += m.indices.len() / 3;
        for &p in &m.positions {
            for k in 0..3 {
                if p[k] < bmin[k] {
                    bmin[k] = p[k];
                }
                if p[k] > bmax[k] {
                    bmax[k] = p[k];
                }
            }
        }

        // Convert BoneDry RH Z-up -> glTF RH Y-up and compute tangents in Y-up space.
        let pos_y: Vec<[f32; 3]> = m.positions.iter().map(|&p| zup_to_yup(p)).collect();
        let nrm_y: Vec<[f32; 3]> = m.normals.iter().map(|&n| zup_to_yup(n)).collect();
        let tan_y = compute_tangents(&pos_y, &nrm_y, &m.uvs, &m.indices);

        let pos_acc = bin_b.push_f32_vec3(&pos_y, true);
        let nrm_acc = bin_b.push_f32_vec3(&nrm_y, false);
        let uv_acc = bin_b.push_f32_vec2(&m.uvs);
        let tan_acc = bin_b.push_f32_vec4(&tan_y);
        let idx_acc = bin_b.push_u32_indices(&m.indices);
        let mat_idx = mat_map[&m.material];

        let m_idx = gltf_meshes.len();
        gltf_meshes.push(json!({
            "name": m.name,
            "primitives": [{
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                    "TANGENT": tan_acc
                },
                "indices": idx_acc,
                "material": mat_idx,
                "mode": 4
            }]
        }));

        let node_idx = nodes.len();
        nodes.push(json!({
            "name": m.name,
            "mesh": m_idx
        }));
        child_indices.push(node_idx);
    }

    if let Some(root_obj) = nodes[0].as_object_mut() {
        root_obj.insert("children".into(), json!(child_indices));
    }

    bin_b.align4();

    let mut gltf = Map::new();
    gltf.insert(
        "asset".into(),
        json!({ "version": "2.0", "generator": "agentrig-kit 0.1" }),
    );
    gltf.insert("scene".into(), json!(0));
    gltf.insert("scenes".into(), json!([{ "name": "Scene", "nodes": [0] }]));
    gltf.insert("nodes".into(), Value::Array(nodes));
    gltf.insert("meshes".into(), Value::Array(gltf_meshes));
    gltf.insert("materials".into(), Value::Array(materials));
    gltf.insert("accessors".into(), Value::Array(bin_b.accessors));
    gltf.insert("bufferViews".into(), Value::Array(bin_b.buffer_views));
    gltf.insert("buffers".into(), json!([{ "byteLength": bin_b.buf.len() }]));
    let texture_count = textures.len();
    if !textures.is_empty() {
        gltf.insert("samplers".into(), Value::Array(samplers));
        gltf.insert("images".into(), Value::Array(images));
        gltf.insert("textures".into(), Value::Array(textures));
    }

    let doc = Value::Object(gltf);
    let glb_bytes = write_glb(path, &doc, &bin_b.buf, &[])?;

    if !bmin[0].is_finite() {
        bmin = [0.0; 3];
        bmax = [0.0; 3];
    }

    Ok(SculptSummary {
        out_path: path.display().to_string(),
        asset_name: bp.asset.name.clone(),
        category: bp.asset.category.clone(),
        mesh_count: meshes.len(),
        vertex_count: total_verts,
        triangle_count: total_tris,
        material_count: mat_map.len(),
        texture_count,
        glb_bytes,
        bounds_zup_min: bmin,
        bounds_zup_max: bmax,
    })
}

fn num_components(acc_type: &str) -> Result<usize, String> {
    match acc_type {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        other => Err(format!("unsupported accessor type '{}'", other)),
    }
}

fn component_size(comp_type: u64) -> Result<usize, String> {
    match comp_type {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        other => Err(format!("unsupported componentType {}", other)),
    }
}

pub fn read_accessor_f32(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<(Vec<f32>, usize), String> {
    let accs = doc
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing accessors".to_string())?;
    let acc = accs
        .get(acc_idx)
        .ok_or_else(|| format!("accessor {} out of range", acc_idx))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(0);
    let acc_type = acc.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let normalized = acc.get("normalized").and_then(|v| v.as_bool()).unwrap_or(false);
    let ncomp = num_components(acc_type)?;
    let csize = component_size(comp_type)?;

    let bv_idx = match acc.get("bufferView").and_then(|v| v.as_u64()) {
        Some(v) => v as usize,
        None => return Ok((vec![0.0; count * ncomp], ncomp)),
    };
    let bvs = doc
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing bufferViews".to_string())?;
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("bufferView {} out of range", bv_idx))?;

    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let elem_size = ncomp * csize;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .map(|s| s as usize)
        .unwrap_or(elem_size);

    let start = bv_off + acc_off;
    let mut out = Vec::with_capacity(count * ncomp);
    for i in 0..count {
        let base = start + i * stride;
        if base + elem_size > bin.len() {
            return Err(format!("accessor {} exceeds BIN buffer length", acc_idx));
        }
        for c in 0..ncomp {
            let off = base + c * csize;
            let val = match comp_type {
                5126 => f32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]]),
                5121 => {
                    let v = bin[off] as f32;
                    if normalized { v / 255.0 } else { v }
                }
                5120 => {
                    let v = (bin[off] as i8) as f32;
                    if normalized { (v / 127.0).max(-1.0) } else { v }
                }
                5123 => {
                    let v = u16::from_le_bytes([bin[off], bin[off + 1]]) as f32;
                    if normalized { v / 65535.0 } else { v }
                }
                5122 => {
                    let v = i16::from_le_bytes([bin[off], bin[off + 1]]) as f32;
                    if normalized { (v / 32767.0).max(-1.0) } else { v }
                }
                5125 => u32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]]) as f32,
                other => return Err(format!("unsupported componentType {}", other)),
            };
            out.push(val);
        }
    }
    Ok((out, ncomp))
}

pub fn read_accessor_u32(doc: &Value, bin: &[u8], acc_idx: usize) -> Result<(Vec<u32>, usize), String> {
    let accs = doc
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing accessors".to_string())?;
    let acc = accs
        .get(acc_idx)
        .ok_or_else(|| format!("accessor {} out of range", acc_idx))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(0);
    let acc_type = acc.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let ncomp = num_components(acc_type)?;
    let csize = component_size(comp_type)?;

    let bv_idx = match acc.get("bufferView").and_then(|v| v.as_u64()) {
        Some(v) => v as usize,
        None => return Ok((vec![0; count * ncomp], ncomp)),
    };
    let bvs = doc
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "missing bufferViews".to_string())?;
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("bufferView {} out of range", bv_idx))?;

    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let elem_size = ncomp * csize;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .map(|s| s as usize)
        .unwrap_or(elem_size);

    let start = bv_off + acc_off;
    let mut out = Vec::with_capacity(count * ncomp);
    for i in 0..count {
        let base = start + i * stride;
        if base + elem_size > bin.len() {
            return Err(format!("accessor {} exceeds BIN buffer length", acc_idx));
        }
        for c in 0..ncomp {
            let off = base + c * csize;
            let val = match comp_type {
                5121 => bin[off] as u32,
                5123 => u16::from_le_bytes([bin[off], bin[off + 1]]) as u32,
                5125 => u32::from_le_bytes([bin[off], bin[off + 1], bin[off + 2], bin[off + 3]]),
                other => return Err(format!("unsupported integer componentType {}", other)),
            };
            out.push(val);
        }
    }
    Ok((out, ncomp))
}

fn read_image_bytes(doc: &Value, bin: &[u8], img_idx: usize) -> Option<Vec<u8>> {
    let img = doc.get("images")?.as_array()?.get(img_idx)?;
    let bv_idx = img.get("bufferView")?.as_u64()? as usize;
    let bv = doc.get("bufferViews")?.as_array()?.get(bv_idx)?;
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let len = bv.get("byteLength")?.as_u64()? as usize;
    if off + len > bin.len() {
        return None;
    }
    Some(bin[off..off + len].to_vec())
}

struct SourcePrim {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    centroid: [f32; 3],
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    diag: f32,
    material: Option<Value>,
}

fn normalize_mesh_name(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some(dot) = s.rfind('.') {
        let suf = &s[dot + 1..];
        if !suf.is_empty() && suf.chars().all(|c| c.is_ascii_digit()) {
            s.truncate(dot);
        }
    }
    s.trim().to_string()
}

fn compute_bbox_stats(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
    if pts.is_empty() {
        return ([0.0; 3], [0.0; 3], [0.0; 3], 1.0);
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    let mut sum = [0.0f64; 3];
    for p in pts {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
            sum[k] += p[k] as f64;
        }
    }
    let inv = 1.0 / (pts.len() as f64);
    let centroid = [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32];
    let dx = mx[0] - mn[0];
    let dy = mx[1] - mn[1];
    let dz = mx[2] - mn[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
    (mn, mx, centroid, diag)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GraftMode {
    Exact,
    Reindexed,
    SpatialTransfer,
    RejectedMismatch,
}

fn transfer_uvs_verified(src: &SourcePrim, tgt_pos: &[[f32; 3]]) -> Option<(Vec<[f32; 2]>, GraftMode)> {
    if src.positions.is_empty() || tgt_pos.is_empty() || src.positions.len() != src.uvs.len() {
        return None;
    }
    let (t_min, t_max, t_cent, t_diag) = compute_bbox_stats(tgt_pos);
    let diag_ref = src.diag.max(t_diag).max(1e-4);
    // Reject obvious geometric mismatch even if names/vertex counts happen to collide
    let cdx = src.centroid[0] - t_cent[0];
    let cdy = src.centroid[1] - t_cent[1];
    let cdz = src.centroid[2] - t_cent[2];
    let cent_dist = (cdx * cdx + cdy * cdy + cdz * cdz).sqrt();
    let diag_ratio = (src.diag / t_diag.max(1e-4)).max(t_diag / src.diag.max(1e-4));

    // Check raw index alignment first (O(N) fast path when vertex order was preserved)
    if src.positions.len() == tgt_pos.len() {
        let mut sq_sum = 0.0f64;
        for (a, b) in src.positions.iter().zip(tgt_pos.iter()) {
            let dx = (a[0] - b[0]) as f64;
            let dy = (a[1] - b[1]) as f64;
            let dz = (a[2] - b[2]) as f64;
            sq_sum += dx * dx + dy * dy + dz * dz;
        }
        let rms = (sq_sum / (tgt_pos.len() as f64)).sqrt() as f32;
        if rms <= diag_ref * 0.002 {
            return Some((src.uvs.clone(), GraftMode::Exact));
        }
    }

    // Reject if overall spatial envelope is wildly different (>35% centroid drift or >1.8x size ratio)
    if cent_dist > diag_ref * 0.35 || diag_ratio > 1.8 {
        return Some((Vec::new(), GraftMode::RejectedMismatch));
    }

    // Build quantized spatial grid in world space (fall back to bbox-normalized if rigid shift >5%)
    let use_norm = cent_dist > diag_ref * 0.05 || (src.diag - t_diag).abs() > diag_ref * 0.05;
    let map_pt = |p: [f32; 3], mn: [f32; 3], mx: [f32; 3]| -> [f32; 3] {
        if use_norm {
            [
                (p[0] - mn[0]) / (mx[0] - mn[0]).max(1e-4),
                (p[1] - mn[1]) / (mx[1] - mn[1]).max(1e-4),
                (p[2] - mn[2]) / (mx[2] - mn[2]).max(1e-4),
            ]
        } else {
            p
        }
    };
    let cell = if use_norm { 0.04f32 } else { (diag_ref * 0.04).max(1e-3) };
    let qkey = |p: [f32; 3]| -> (i64, i64, i64) {
        (
            (p[0] / cell).floor() as i64,
            (p[1] / cell).floor() as i64,
            (p[2] / cell).floor() as i64,
        )
    };

    let src_mapped: Vec<[f32; 3]> = src
        .positions
        .iter()
        .map(|&p| map_pt(p, src.bbox_min, src.bbox_max))
        .collect();
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(src_mapped.len());
    for (si, &sp) in src_mapped.iter().enumerate() {
        grid.entry(qkey(sp)).or_default().push(si);
    }

    let mut out_uvs = Vec::with_capacity(tgt_pos.len());
    let mut sq_err = 0.0f64;
    for &tp_raw in tgt_pos {
        let tp = map_pt(tp_raw, t_min, t_max);
        let base = qkey(tp);
        let mut best_i = usize::MAX;
        let mut best_d2 = f32::INFINITY;
        for ox in -1..=1 {
            for oy in -1..=1 {
                for oz in -1..=1 {
                    if let Some(bucket) = grid.get(&(base.0 + ox, base.1 + oy, base.2 + oz)) {
                        for &si in bucket {
                            let sp = src_mapped[si];
                            let d2 = (sp[0] - tp[0]).powi(2) + (sp[1] - tp[1]).powi(2) + (sp[2] - tp[2]).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_i = si;
                            }
                        }
                    }
                }
            }
        }
        if best_i == usize::MAX {
            for (si, &sp) in src_mapped.iter().enumerate() {
                let d2 = (sp[0] - tp[0]).powi(2) + (sp[1] - tp[1]).powi(2) + (sp[2] - tp[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = si;
                }
            }
        }
        sq_err += best_d2 as f64;
        out_uvs.push(src.uvs[best_i]);
    }

    let rms = (sq_err / (tgt_pos.len() as f64)).sqrt() as f32;
    let limit = if use_norm { 0.12 } else { diag_ref * 0.08 };
    if rms > limit {
        return Some((Vec::new(), GraftMode::RejectedMismatch));
    }

    let mode = if src.positions.len() == tgt_pos.len() {
        GraftMode::Reindexed
    } else {
        GraftMode::SpatialTransfer
    };
    Some((out_uvs, mode))
}

struct SourceIndex {
    exact: HashMap<String, Vec<SourcePrim>>,
    norm: HashMap<String, Vec<String>>,
}

fn extract_source_parts(src: &GlbDoc) -> SourceIndex {
    let mut exact: HashMap<String, Vec<SourcePrim>> = HashMap::new();
    let mut norm: HashMap<String, Vec<String>> = HashMap::new();
    let Some(meshes) = src.doc.get("meshes").and_then(|v| v.as_array()) else {
        return SourceIndex { exact, norm };
    };
    let materials = src
        .doc
        .get("materials")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    for mesh in meshes {
        let mname = mesh.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if mname.is_empty() {
            continue;
        }
        let mut entries = Vec::new();
        if let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) {
            for prim in prims {
                let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) else {
                    continue;
                };
                let (Some(pos_i), Some(uv_i)) = (
                    attrs.get("POSITION").and_then(|v| v.as_u64()),
                    attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()),
                ) else {
                    continue;
                };
                let Ok((pos_flat, 3)) = read_accessor_f32(&src.doc, &src.bin, pos_i as usize) else {
                    continue;
                };
                let Ok((uv_flat, 2)) = read_accessor_f32(&src.doc, &src.bin, uv_i as usize) else {
                    continue;
                };
                let positions: Vec<[f32; 3]> = pos_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                let uvs: Vec<[f32; 2]> = uv_flat.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
                let (bbox_min, bbox_max, centroid, diag) = compute_bbox_stats(&positions);
                let mat = prim
                    .get("material")
                    .and_then(|v| v.as_u64())
                    .and_then(|mi| materials.get(mi as usize))
                    .cloned();
                entries.push(SourcePrim {
                    positions,
                    uvs,
                    centroid,
                    bbox_min,
                    bbox_max,
                    diag,
                    material: mat,
                });
            }
        }
        if !entries.is_empty() {
            let nkey = normalize_mesh_name(&mname);
            norm.entry(nkey).or_default().push(mname.clone());
            exact.insert(mname, entries);
        }
    }
    SourceIndex { exact, norm }
}

fn find_source_candidate<'a>(
    idx: &'a SourceIndex,
    mname: &str,
    pi: usize,
    tgt_pos: &[[f32; 3]],
) -> Option<&'a SourcePrim> {
    let (_, _, t_cent, t_diag) = compute_bbox_stats(tgt_pos);
    let pick_closest = |names: &[String]| -> Option<&'a SourcePrim> {
        let mut best: Option<&'a SourcePrim> = None;
        let mut best_score = f32::INFINITY;
        for nm in names {
            if let Some(entries) = idx.exact.get(nm) {
                for (ei, e) in entries.iter().enumerate() {
                    let cd = ((e.centroid[0] - t_cent[0]).powi(2)
                        + (e.centroid[1] - t_cent[1]).powi(2)
                        + (e.centroid[2] - t_cent[2]).powi(2))
                        .sqrt();
                    let dd = (e.diag - t_diag).abs();
                    let prim_pen = if ei == pi { 0.0 } else { 0.02 };
                    let count_pen = if e.positions.len() == tgt_pos.len() { 0.0 } else { 0.01 };
                    let sc = cd + dd + prim_pen + count_pen;
                    if sc < best_score {
                        best_score = sc;
                        best = Some(e);
                    }
                }
            }
        }
        best
    };

    if let Some(entries) = idx.exact.get(mname) {
        if entries.len() == 1 {
            return Some(&entries[0]);
        }
        return Some(&entries[pi.min(entries.len() - 1)]);
    }
    let nkey = normalize_mesh_name(mname);
    if let Some(cands) = idx.norm.get(&nkey) {
        return pick_closest(cands);
    }
    None
}

/// Graft `TEXCOORD_0`, freshly-computed `TANGENT`, and embedded PBR textures/materials
/// from `source_path` onto `target_path` (matching BoneDry-exported meshes by name & vertex count).
/// Synthesize triplanar `TEXCOORD_0` UVs directly from 3D positions & normals for
/// engine-synthesized meshes (e.g. BoneDry `equip()` props or `cloth_*` sheets) that
/// were not present in the source sculpt GLB.
fn triplanar_uvs(positions: &[[f32; 3]], normals: Option<&[[f32; 3]]>, scale: f32) -> Vec<[f32; 2]> {
    let mut out = Vec::with_capacity(positions.len());
    for (i, p) in positions.iter().enumerate() {
        let uv = if let Some(nrms) = normals.and_then(|ns| ns.get(i)) {
            let ax = nrms[0].abs();
            let ay = nrms[1].abs();
            let az = nrms[2].abs();
            if ax >= ay && ax >= az {
                [p[1] * scale, p[2] * scale]
            } else if ay >= ax && ay >= az {
                [p[0] * scale, p[2] * scale]
            } else {
                [p[0] * scale, p[1] * scale]
            }
        } else {
            [p[0] * scale, p[1] * scale]
        };
        out.push(uv);
    }
    out
}

pub fn graft_glb(source_path: &Path, target_path: &Path) -> Result<GraftSummary, String> {
    let src = load_glb(source_path)?;
    let src_parts = extract_source_parts(&src);
    let file_name = target_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| target_path.display().to_string());

    if src_parts.exact.is_empty() {
        return Ok(GraftSummary {
            file: file_name,
            grafted_meshes: 0,
            exact_matched: 0,
            reindexed_meshes: 0,
            spatial_transferred: 0,
            triplanar_fallbacks: 0,
            rejected_mismatches: 0,
            textures: 0,
            images: 0,
        });
    }

    let mut tgt = load_glb(target_path)?;
    let orig_bin = tgt.bin.clone();
    let orig_doc = tgt.doc.clone();

    let mut bin_buf = tgt.bin;
    let obj = tgt
        .doc
        .as_object_mut()
        .ok_or_else(|| "target GLB root JSON is not an object".to_string())?;

    let mut bvs = obj
        .remove("bufferViews")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut accs = obj
        .remove("accessors")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut mats = obj
        .remove("materials")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut textures = obj
        .remove("textures")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut images = obj
        .remove("images")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut samplers = obj
        .remove("samplers")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut meshes = obj
        .remove("meshes")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();

    let align4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };
    let push_bytes = |buf: &mut Vec<u8>, bvs: &mut Vec<Value>, raw: &[u8], target: Option<u32>| -> usize {
        align4(buf);
        let off = buf.len();
        buf.extend_from_slice(raw);
        let mut bv = Map::new();
        bv.insert("buffer".into(), json!(0));
        bv.insert("byteOffset".into(), json!(off));
        bv.insert("byteLength".into(), json!(raw.len()));
        if let Some(t) = target {
            bv.insert("target".into(), json!(t));
        }
        let idx = bvs.len();
        bvs.push(Value::Object(bv));
        idx
    };

    let src_textures = src
        .doc
        .get("textures")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let src_samplers = src
        .doc
        .get("samplers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut src_tex_map: HashMap<usize, usize> = HashMap::new();
    let mut src_samp_map: HashMap<usize, usize> = HashMap::new();

    let mut copy_texture = |src_tex_idx: usize,
                            bin_buf: &mut Vec<u8>,
                            bvs: &mut Vec<Value>,
                            images: &mut Vec<Value>,
                            samplers: &mut Vec<Value>,
                            textures: &mut Vec<Value>|
     -> Option<usize> {
        if let Some(&mapped) = src_tex_map.get(&src_tex_idx) {
            return Some(mapped);
        }
        let stex = src_textures.get(src_tex_idx)?;
        let simg = stex.get("source")?.as_u64()? as usize;
        let png = read_image_bytes(&src.doc, &src.bin, simg)?;
        let bv_idx = push_bytes(bin_buf, bvs, &png, None);
        let img_idx = images.len();
        images.push(json!({
            "bufferView": bv_idx,
            "mimeType": "image/png"
        }));
        let ssamp_i = stex.get("sampler").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let tsamp_i = if let Some(&m) = src_samp_map.get(&ssamp_i) {
            m
        } else {
            let samp_obj = src_samplers.get(ssamp_i).cloned().unwrap_or_else(|| {
                json!({
                    "magFilter": 9729,
                    "minFilter": 9987,
                    "wrapS": 10497,
                    "wrapT": 10497
                })
            });
            let idx = samplers.len();
            samplers.push(samp_obj);
            src_samp_map.insert(ssamp_i, idx);
            idx
        };
        let tex_idx = textures.len();
        textures.push(json!({
            "sampler": tsamp_i,
            "source": img_idx
        }));
        src_tex_map.insert(src_tex_idx, tex_idx);
        Some(tex_idx)
    };

    let mut grafted = 0usize;
    let mut exact_matched = 0usize;
    let mut reindexed_meshes = 0usize;
    let mut spatial_transferred = 0usize;
    let mut triplanar_fallbacks = 0usize;
    let mut rejected_mismatches = 0usize;

    for mesh in &mut meshes {
        let mname = mesh
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let Some(prims) = mesh.get_mut("primitives").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for (pi, prim) in prims.iter_mut().enumerate() {
            let Some(prim_obj) = prim.as_object_mut() else {
                continue;
            };
            let pos_acc_i = match prim_obj
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
            {
                Some(i) => i as usize,
                None => continue,
            };
            let Ok((pos_flat, 3)) = read_accessor_f32(&orig_doc, &orig_bin, pos_acc_i) else {
                continue;
            };
            let pos_v3: Vec<[f32; 3]> = pos_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let vcount = pos_v3.len();
            let cand_entry = find_source_candidate(&src_parts, &mname, pi, &pos_v3);
            let verified = cand_entry.and_then(|e| transfer_uvs_verified(e, &pos_v3).map(|r| (e, r)));

            let (matched_entry, verified_uvs) = match verified {
                Some((e, (uvs, GraftMode::Exact))) => {
                    exact_matched += 1;
                    (Some(e), Some(uvs))
                }
                Some((e, (uvs, GraftMode::Reindexed))) => {
                    reindexed_meshes += 1;
                    (Some(e), Some(uvs))
                }
                Some((e, (uvs, GraftMode::SpatialTransfer))) => {
                    spatial_transferred += 1;
                    (Some(e), Some(uvs))
                }
                Some((_, (_, GraftMode::RejectedMismatch))) => {
                    rejected_mismatches += 1;
                    (None, None)
                }
                None => (None, None),
            };

            let has_uv = prim_obj
                .get("attributes")
                .and_then(|a| a.get("TEXCOORD_0"))
                .is_some();
            if matched_entry.is_none() && has_uv {
                continue;
            }

            let nrm_v3_opt: Option<Vec<[f32; 3]>> = prim_obj
                .get("attributes")
                .and_then(|a| a.get("NORMAL"))
                .and_then(|v| v.as_u64())
                .and_then(|nrm_i| read_accessor_f32(&orig_doc, &orig_bin, nrm_i as usize).ok())
                .filter(|(_, c)| *c == 3)
                .map(|(nrm_flat, _)| nrm_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());

            let uv_vec: Vec<[f32; 2]> = if let Some(uvs) = verified_uvs {
                uvs
            } else {
                triplanar_fallbacks += 1;
                triplanar_uvs(&pos_v3, nrm_v3_opt.as_deref(), 2.0)
            };

            // Append TEXCOORD_0
            let mut uv_raw = Vec::with_capacity(uv_vec.len() * 8);
            for uv in &uv_vec {
                uv_raw.extend_from_slice(&uv[0].to_le_bytes());
                uv_raw.extend_from_slice(&uv[1].to_le_bytes());
            }
            let uv_bv = push_bytes(&mut bin_buf, &mut bvs, &uv_raw, Some(34962));
            let uv_acc = accs.len();
            accs.push(json!({
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": uv_vec.len(),
                "type": "VEC2"
            }));

            // Compute TANGENT in target GLB native coordinate space if NORMAL exists
            let mut tan_acc_opt: Option<usize> = None;
            if let Some(nrm_v3) = &nrm_v3_opt {
                if nrm_v3.len() == vcount {
                    let indices: Vec<u32> = if let Some(idx_i) = prim_obj.get("indices").and_then(|v| v.as_u64()) {
                        read_accessor_u32(&orig_doc, &orig_bin, idx_i as usize)
                            .map(|(v, _)| v)
                            .unwrap_or_else(|_| (0..vcount as u32).collect())
                    } else {
                        (0..vcount as u32).collect()
                    };
                    let tangents = compute_tangents(&pos_v3, nrm_v3, &uv_vec, &indices);
                    let mut tan_raw = Vec::with_capacity(tangents.len() * 16);
                    for t in &tangents {
                        for k in 0..4 {
                            tan_raw.extend_from_slice(&t[k].to_le_bytes());
                        }
                    }
                    let tan_bv = push_bytes(&mut bin_buf, &mut bvs, &tan_raw, Some(34962));
                    let tan_acc = accs.len();
                    accs.push(json!({
                        "bufferView": tan_bv,
                        "componentType": 5126,
                        "count": tangents.len(),
                        "type": "VEC4"
                    }));
                    tan_acc_opt = Some(tan_acc);
                }
            }

            if let Some(attrs) = prim_obj.get_mut("attributes").and_then(|v| v.as_object_mut()) {
                attrs.insert("TEXCOORD_0".into(), json!(uv_acc));
                if let Some(ta) = tan_acc_opt {
                    attrs.insert("TANGENT".into(), json!(ta));
                }
            }

            // Copy material + PBR textures (only for meshes matched from source sculpt)
            if let Some(src_mat) = matched_entry.and_then(|e| e.material.as_ref()) {
                let mi = match prim_obj.get("material").and_then(|v| v.as_u64()) {
                    Some(i) if (i as usize) < mats.len() => i as usize,
                    _ => {
                        let i = mats.len();
                        mats.push(json!({}));
                        prim_obj.insert("material".into(), json!(i));
                        i
                    }
                };
                if let Some(tmat) = mats[mi].as_object_mut() {
                    if let Some(name) = src_mat.get("name") {
                        tmat.insert("name".into(), name.clone());
                    }
                    if let Some(spbr) = src_mat.get("pbrMetallicRoughness").and_then(|v| v.as_object()) {
                        let tpbr = tmat
                            .entry("pbrMetallicRoughness".to_string())
                            .or_insert_with(|| json!({}));
                        if let Some(tpbr_obj) = tpbr.as_object_mut() {
                            for fk in ["baseColorFactor", "metallicFactor", "roughnessFactor"] {
                                if let Some(val) = spbr.get(fk) {
                                    tpbr_obj.insert(fk.into(), val.clone());
                                }
                            }
                            for tk in ["baseColorTexture", "metallicRoughnessTexture"] {
                                if let Some(src_ti) = spbr
                                    .get(tk)
                                    .and_then(|v| v.get("index"))
                                    .and_then(|v| v.as_u64())
                                {
                                    if let Some(nt) = copy_texture(
                                        src_ti as usize,
                                        &mut bin_buf,
                                        &mut bvs,
                                        &mut images,
                                        &mut samplers,
                                        &mut textures,
                                    ) {
                                        tpbr_obj.insert(tk.into(), json!({ "index": nt }));
                                    }
                                }
                            }
                        }
                    }
                    for tk in ["normalTexture", "occlusionTexture", "emissiveTexture"] {
                        if let Some(src_ti) = src_mat
                            .get(tk)
                            .and_then(|v| v.get("index"))
                            .and_then(|v| v.as_u64())
                        {
                            if let Some(nt) = copy_texture(
                                src_ti as usize,
                                &mut bin_buf,
                                &mut bvs,
                                &mut images,
                                &mut samplers,
                                &mut textures,
                            ) {
                                tmat.insert(tk.into(), json!({ "index": nt }));
                            }
                        }
                    }
                    if let Some(ef) = src_mat.get("emissiveFactor") {
                        tmat.insert("emissiveFactor".into(), ef.clone());
                    }
                    if src_mat.get("doubleSided").and_then(|v| v.as_bool()) == Some(true) {
                        tmat.insert("doubleSided".into(), json!(true));
                    }
                }
            }

            grafted += 1;
        }
    }

    obj.insert("meshes".into(), Value::Array(meshes));
    obj.insert("bufferViews".into(), Value::Array(bvs));
    obj.insert("accessors".into(), Value::Array(accs));
    if !mats.is_empty() {
        obj.insert("materials".into(), Value::Array(mats));
    }
    if !textures.is_empty() {
        obj.insert("textures".into(), Value::Array(textures));
    }
    if !images.is_empty() {
        obj.insert("images".into(), Value::Array(images));
    }
    if !samplers.is_empty() {
        obj.insert("samplers".into(), Value::Array(samplers));
    }

    let img_count = obj.get("images").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);

    if grafted > 0 {
        align4(&mut bin_buf);
        obj.insert("buffers".into(), json!([{ "byteLength": bin_buf.len() }]));
        write_glb(target_path, &tgt.doc, &bin_buf, &tgt.trailing)?;
    }

    Ok(GraftSummary {
        file: file_name,
        grafted_meshes: grafted,
        exact_matched,
        reindexed_meshes,
        spatial_transferred,
        triplanar_fallbacks,
        rejected_mismatches,
        textures: src_tex_map.len(),
        images: img_count,
    })
}


/// Polish all triangle mesh primitives inside `in_path` (creased Taubin smoothing, bounded
/// dihedral sharpening, degenerate removal, seam-welded normals & MikkTSpace tangents) and
/// write a clean GLB to `out_path` while preserving existing `COLOR_0`, `TEXCOORD_0`, materials,
/// textures, and images.
pub fn polish_glb(
    in_path: &Path,
    out_path: &Path,
    taubin_passes: u8,
    sharpen: f32,
    crease_deg: Option<f32>,
) -> Result<PolishSummary, String> {
    let mut doc_wrap = load_glb(in_path)?;
    let orig_bin = doc_wrap.bin.clone();
    let orig_doc = doc_wrap.doc.clone();
    let mut bin_buf = doc_wrap.bin;

    let obj = doc_wrap
        .doc
        .as_object_mut()
        .ok_or_else(|| "input GLB root JSON is not an object".to_string())?;
    let mut bvs = obj
        .remove("bufferViews")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut accs = obj
        .remove("accessors")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let mut meshes = obj
        .remove("meshes")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();

    let align4 = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };
    let push_f32_v3 = |buf: &mut Vec<u8>,
                       bvs: &mut Vec<Value>,
                       accs: &mut Vec<Value>,
                       data: &[[f32; 3]],
                       minmax: bool|
     -> usize {
        align4(buf);
        let off = buf.len();
        let mut raw = Vec::with_capacity(data.len() * 12);
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for v in data {
            raw.extend_from_slice(&v[0].to_le_bytes());
            raw.extend_from_slice(&v[1].to_le_bytes());
            raw.extend_from_slice(&v[2].to_le_bytes());
            if minmax {
                for k in 0..3 {
                    if v[k] < mn[k] {
                        mn[k] = v[k];
                    }
                    if v[k] > mx[k] {
                        mx[k] = v[k];
                    }
                }
            }
        }
        buf.extend_from_slice(&raw);
        let bv_idx = bvs.len();
        bvs.push(json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": raw.len(),
            "target": 34962
        }));
        let mut acc = Map::new();
        acc.insert("bufferView".into(), json!(bv_idx));
        acc.insert("componentType".into(), json!(5126));
        acc.insert("count".into(), json!(data.len()));
        acc.insert("type".into(), json!("VEC3"));
        if minmax && !data.is_empty() {
            acc.insert("min".into(), json!([mn[0], mn[1], mn[2]]));
            acc.insert("max".into(), json!([mx[0], mx[1], mx[2]]));
        }
        let idx = accs.len();
        accs.push(Value::Object(acc));
        idx
    };
    let push_f32_v4 = |buf: &mut Vec<u8>,
                       bvs: &mut Vec<Value>,
                       accs: &mut Vec<Value>,
                       data: &[[f32; 4]]|
     -> usize {
        align4(buf);
        let off = buf.len();
        let mut raw = Vec::with_capacity(data.len() * 16);
        for v in data {
            raw.extend_from_slice(&v[0].to_le_bytes());
            raw.extend_from_slice(&v[1].to_le_bytes());
            raw.extend_from_slice(&v[2].to_le_bytes());
            raw.extend_from_slice(&v[3].to_le_bytes());
        }
        buf.extend_from_slice(&raw);
        let bv_idx = bvs.len();
        bvs.push(json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": raw.len(),
            "target": 34962
        }));
        let idx = accs.len();
        accs.push(json!({
            "bufferView": bv_idx,
            "componentType": 5126,
            "count": data.len(),
            "type": "VEC4"
        }));
        idx
    };
    let push_u32_idx = |buf: &mut Vec<u8>,
                        bvs: &mut Vec<Value>,
                        accs: &mut Vec<Value>,
                        data: &[u32]|
     -> usize {
        align4(buf);
        let off = buf.len();
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &ix in data {
            raw.extend_from_slice(&ix.to_le_bytes());
        }
        buf.extend_from_slice(&raw);
        let bv_idx = bvs.len();
        bvs.push(json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": raw.len(),
            "target": 34963
        }));
        let idx = accs.len();
        accs.push(json!({
            "bufferView": bv_idx,
            "componentType": 5125,
            "count": data.len(),
            "type": "SCALAR"
        }));
        idx
    };

    let mut meshes_polished = 0usize;
    let mut vertices_total = 0usize;
    let mut triangles_in = 0usize;
    let mut triangles_out = 0usize;
    let mut degenerates_removed = 0usize;

    for mesh in &mut meshes {
        let Some(prims) = mesh.get_mut("primitives").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for prim in prims {
            // Skip non-triangle modes if explicitly specified (mode != 4).
            if let Some(mode) = prim.get("mode").and_then(|v| v.as_u64()) {
                if mode != 4 {
                    continue;
                }
            }
            let pos_acc = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64());
            let Some(pos_acc_idx) = pos_acc else {
                continue;
            };
            let (p_flat, p_comps) = read_accessor_f32(&orig_doc, &orig_bin, pos_acc_idx as usize)?;
            if p_comps < 3 || p_flat.is_empty() {
                continue;
            }
            let mut pos: Vec<[f32; 3]> = p_flat
                .chunks_exact(p_comps)
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            let vcount = pos.len();

            let uvs: Option<Vec<[f32; 2]>> = prim
                .get("attributes")
                .and_then(|a| a.get("TEXCOORD_0"))
                .and_then(|v| v.as_u64())
                .and_then(|ai| read_accessor_f32(&orig_doc, &orig_bin, ai as usize).ok())
                .and_then(|(flat, comps)| {
                    if comps >= 2 && flat.len() == vcount * comps {
                        Some(flat.chunks_exact(comps).map(|c| [c[0], c[1]]).collect())
                    } else {
                        None
                    }
                });

            let indices: Vec<u32> = if let Some(ii) = prim.get("indices").and_then(|v| v.as_u64()) {
                let (idx_raw, _) = read_accessor_u32(&orig_doc, &orig_bin, ii as usize)?;
                idx_raw
            } else {
                (0..vcount as u32).collect()
            };
            let tri_in = indices.len() / 3;
            triangles_in += tri_in;

            let (valid_idx, normals, tangents, deg) = polish_mesh_attributes(
                &mut pos,
                uvs.as_deref(),
                &indices,
                taubin_passes,
                sharpen,
                crease_deg,
            );
            degenerates_removed += deg;
            triangles_out += valid_idx.len() / 3;
            vertices_total += vcount;

            let p_new = push_f32_v3(&mut bin_buf, &mut bvs, &mut accs, &pos, true);
            let n_new = push_f32_v3(&mut bin_buf, &mut bvs, &mut accs, &normals, false);
            let t_new = tangents.as_ref().map(|tan| push_f32_v4(&mut bin_buf, &mut bvs, &mut accs, tan));
            let i_new = if deg > 0 || prim.get("indices").is_none() {
                Some(push_u32_idx(&mut bin_buf, &mut bvs, &mut accs, &valid_idx))
            } else {
                None
            };

            if let Some(attrs) = prim.get_mut("attributes").and_then(|v| v.as_object_mut()) {
                attrs.insert("POSITION".into(), json!(p_new));
                attrs.insert("NORMAL".into(), json!(n_new));
                if let Some(ti) = t_new {
                    attrs.insert("TANGENT".into(), json!(ti));
                }
            }
            if let Some(ii) = i_new {
                if let Some(pobj) = prim.as_object_mut() {
                    pobj.insert("indices".into(), json!(ii));
                }
            }
            meshes_polished += 1;
        }
    }

    obj.insert("meshes".into(), Value::Array(meshes));
    obj.insert("bufferViews".into(), Value::Array(bvs));
    obj.insert("accessors".into(), Value::Array(accs));
    align4(&mut bin_buf);
    obj.insert("buffers".into(), json!([{ "byteLength": bin_buf.len() }]));
    write_glb(out_path, &doc_wrap.doc, &bin_buf, &doc_wrap.trailing)?;

    let file_name = in_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| in_path.display().to_string());
    Ok(PolishSummary {
        file: file_name,
        out_path: out_path.display().to_string(),
        meshes_polished,
        vertices: vertices_total,
        triangles_in,
        triangles_out,
        degenerates_removed,
        taubin_passes,
        sharpen,
    })
}
