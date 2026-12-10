pub mod biped;
pub mod cor;
pub mod d2;
pub mod gvb;
pub mod inertia;
pub mod pis;
pub mod props;
pub mod rigid;
pub mod skin;
pub mod skin_metrics;
pub mod skin_refine;
pub mod tree;
pub mod twist;

pub use biped::build_standard_biped_rig;
pub use cor::{
    compute_cor_centers, deform_cor, deform_dqs, deform_lbs, deform_skinned_mesh,
};
pub use d2::{
    bind_rigid_2d, bind_skin_2d, build_biped_2d, build_car_2d, build_chest_prop_2d, build_plant_2d,
    build_quadruped_2d, build_ragdoll_2d, build_rope_2d, build_sign_prop_2d, build_weapon_prop_2d,
    combine_mass_props_2d, compute_cor_centers_2d, compute_mesh2d_inertia,
    compute_polygon_inertia, compute_shape2d_inertia, decompose_convex_2d, deform_cor_2d,
    deform_dual_complex_2d, deform_lbs_2d, deform_skinned_mesh_2d, recompute_rig2d_inertia,
    PartInput2D, Skin2DConfig, Skin2DMethod,
};
pub use gvb::{bind_geodesic_voxel, GvbConfig, GvbDistanceCache};
pub use inertia::compute_polyhedral_inertia;
pub use props::{
    build_chest_prop_3d, build_door_prop_3d, build_quadruped_rig_3d, build_rope_3d,
    build_weapon_prop_3d,
};
pub use rigid::{bind_rigid_assembly, recompute_rig_inertia, PartInput};
pub use skin::{RigidBinder, SkinBinder, SkinMethod};
pub use skin_metrics::{
    motion_preservation, sample_skin_poses, skin_quality, MotionPreservation, SkinPoseConfig,
    SkinQualityReport,
};
pub use skin_refine::{refine_skin, RefineConfig, RefineMethod, RefineReport};
pub use tree::build_rootcause_tree_rig;
pub use twist::{bake_twist_bones, TwistBakeSpec};
