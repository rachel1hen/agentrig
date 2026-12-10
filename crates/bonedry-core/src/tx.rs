use crate::clip::Clip;
use crate::d2::{Clip2D, Mesh2D, Rig2D};
use crate::mesh::TriMesh;
use crate::rig::RigGraph;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Active scene domain in [`SceneState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneDomain {
    #[default]
    D3,
    D2,
}

/// O(1) Copy-on-Write scene state backed by Arc snapshots (supports both 3D and 2D domains).
#[derive(Debug, Clone)]
pub struct SceneState {
    pub active_domain: SceneDomain,
    pub units_scale: f64,
    /// Pixels per meter for 2D `units("px", ppu=...)` mode and pixel-space exporters.
    pub ppu_2d: f64,
    pub parts: Arc<BTreeMap<String, Arc<TriMesh>>>,
    pub rig: Option<Arc<RigGraph>>,
    pub clips: Arc<BTreeMap<String, Arc<Clip>>>,
    pub active_clip: Option<String>,
    pub parts_2d: Arc<BTreeMap<String, Arc<Mesh2D>>>,
    pub rig_2d: Option<Arc<Rig2D>>,
    pub clips_2d: Arc<BTreeMap<String, Arc<Clip2D>>>,
    pub active_clip_2d: Option<String>,
}

impl Default for SceneState {
    fn default() -> Self {
        Self {
            active_domain: SceneDomain::D3,
            units_scale: 1.0,
            ppu_2d: 100.0,
            parts: Arc::new(BTreeMap::new()),
            rig: None,
            clips: Arc::new(BTreeMap::new()),
            active_clip: None,
            parts_2d: Arc::new(BTreeMap::new()),
            rig_2d: None,
            clips_2d: Arc::new(BTreeMap::new()),
            active_clip_2d: None,
        }
    }
}

/// Transactional state manager mirroring Forma's `tx(checkpoint/rollback/undo/reset)`.
#[derive(Debug, Default)]
pub struct TxStore {
    pub current: SceneState,
    undo_stack: Vec<SceneState>,
    checkpoints: BTreeMap<String, SceneState>,
}

impl TxStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_undo(&mut self) {
        self.undo_stack.push(self.current.clone());
    }

    pub fn checkpoint(&mut self, tag: impl Into<String>) {
        self.checkpoints.insert(tag.into(), self.current.clone());
    }

    pub fn rollback(&mut self, tag: &str) -> Result<(), String> {
        let snap = self
            .checkpoints
            .get(tag)
            .cloned()
            .ok_or_else(|| format!("unknown checkpoint '{tag}'"))?;
        self.undo_stack.push(self.current.clone());
        self.current = snap;
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), String> {
        let prev = self
            .undo_stack
            .pop()
            .ok_or_else(|| "undo stack is empty".to_string())?;
        self.current = prev;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.current = SceneState::default();
        self.undo_stack.clear();
        self.checkpoints.clear();
    }

    pub fn checkpoint_names(&self) -> Vec<String> {
        self.checkpoints.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_clears_scene_undo_and_checkpoints() {
        let mut store = TxStore::new();
        store.current.units_scale = 2.5;
        store.push_undo();
        store.checkpoint("saved");
        store.reset();
        assert!((store.current.units_scale - 1.0).abs() < f64::EPSILON);
        assert!(store.checkpoint_names().is_empty());
        assert!(store.undo().is_err());
    }
}
