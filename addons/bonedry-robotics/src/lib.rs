pub mod iso9283;
pub mod lint;
pub mod mjcf;
pub mod urdf;

use bonedry_core::{AddonManifest, BoneDryAddon, ExporterAddon, LintRuleAddon};
pub use iso9283::{IsoCube, PositionPoseStats, ISO_CYCLES, ISO_CYCLE_ORDER};
pub use lint::RoboticsInertiaLint;
pub use mjcf::{emit_mjcf_xml, MjcfExporter};
pub use urdf::{emit_urdf_with_loss_report, LossEntry, UrdfExporter, UrdfLossReport};

/// First-party Forma-style robotics addon: MuJoCo `.mjcf`, ROS 2 `.urdf` + `export_loss_report.json`,
/// and physical inertia lint rules.
pub struct RoboticsAddon;

impl BoneDryAddon for RoboticsAddon {
    fn manifest(&self) -> AddonManifest {
        AddonManifest {
            id: "bonedry-robotics".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            description: "MuJoCo (.mjcf/.xml) & ROS 2 (.urdf + export_loss_report.json) exporters with robotics inertia lint".into(),
            extensions: vec![".mjcf".into(), ".xml".into(), ".urdf".into()],
            profiles: vec!["mujoco".into(), "ros2-urdf".into()],
        }
    }

    fn exporters(&self) -> Vec<Box<dyn ExporterAddon>> {
        vec![Box::new(MjcfExporter), Box::new(UrdfExporter)]
    }

    fn lint_rules(&self) -> Vec<Box<dyn LintRuleAddon>> {
        vec![Box::new(RoboticsInertiaLint)]
    }
}
