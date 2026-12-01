// Port of VocalTract.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// The geometrical 3D vocal tract model: anatomy, parameters, shapes, surfaces, center line,
// cross-sections, area function and tube. All lengths are in cm, areas in cm^2.
//
// Differences in form:
// - Counts and sizes are i32 as in the C++ (`static const int`); the surface and parameter
//   indices (SurfaceIndex, ParamIndex) are usize, because they index arrays.
// - C++ out-parameters are return values: getCrossProfiles() returns the articulator,
//   getImportantLipPoints() a tuple, getCenterLinePos() (pos, bestIndex, bestT), and so on.
//   getCrossProfiles()'s unused `debug` argument is dropped.
// - The C++ throws std::string, XmlException or (once) a const char*; here that is an
//   XmlFailure: Message for a std::string, Exception for an XmlException.
// - writeToXml() and friends write into a String instead of an ostream. The C++ leaves the
//   stream at setprecision(4) after writeAnatomyXml(); a caller that writes doubles to the same
//   stream afterwards (Speaker) must do the same.
// - The mesh export (saveAsObjFile) is not ported (PORTING.md).
//
// State that carries over from one calculation to the next (for parallel frames later):
// - calculateAll() writes back into param[].x: every value is clamped to [min, max], and
//   restrictTongueParams() replaces TRX, TRY, TBX, TBY (and TS1-3) by their restricted values
//   (with automaticTongueRootCalc, calcTongue() first sets TRX and TRY from TCX, TCY and the
//   hyoid). TCX, TCY, TTX and TTY are restored to the values that were set.
// - incisorPos_cm keeps its old value when no center line segment crosses the x of the upper
//   incisors (for strongly retracted lips, for example); the old value then also decides where
//   the minimum incisor area applies (cross-sections, tube sections) and is the Tube's teeth
//   position. This is the one result that depends on the frames before (tests/vocal_tract.rs).
// - The tile tables of the surfaces are rebuilt lazily after calcSurfaces() resets
//   intersectionsPrepared[], and the line strips cache their curve parameters; neither
//   changes a result.
// - param[HY].limitedX: calcSurfaces() only lowers it, so it relies on calculateAll() having
//   set it to x first.
// Everything else is recomputed from param[].x and the anatomy on every calculateAll().

use crate::constants::M_PI;
use crate::geometry::{get_circle_tangent, get_ellipse_tangent, Point2D, Point3D};
use crate::signal::double_to_int;
use crate::splines::{BezierCurve3D, LineStrip2D, LineStrip3D, Spline3DCurve};
use crate::surface::{Surface, TriangleCut};
use crate::tube::{Articulator, Tube};
use crate::xml::{xml_parse_file, xml_parse_string, XmlFailure, XmlHelper, XmlNode};
use std::fmt;

/// Whether the tile tables of the surfaces are used for the intersections (a static global in
/// the C++).
const MAKE_FASTER_INTERSECTIONS: bool = true;

// ----------------------------------------------------------------------------
// Data types.
// ----------------------------------------------------------------------------

/// A time-variant vocal tract parameter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Param {
    /// Parameter value set by the user or defined as target.
    pub x: f64,
    /// Parameter value limited by biomechanical constraints.
    pub limited_x: f64,
    pub min: f64,
    pub max: f64,
    pub neutral: f64,
    /// Long name, e.g. "Horizontal tongue body position".
    pub description: String,
    /// Abbreviation, e.g. "TCX".
    pub name: String,
    pub unit: String,
}

/// The anatomical, articulation-invariant shape parameters of the vocal tract.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Anatomy {
    pub palate_points: [Point3D; VocalTract::NUM_PALATE_RIBS as usize],
    pub palate_angle_deg: [f64; VocalTract::NUM_PALATE_RIBS as usize],
    pub palate_height_cm: [f64; VocalTract::NUM_PALATE_RIBS as usize],
    pub upper_teeth_height_cm: [f64; VocalTract::NUM_PALATE_RIBS as usize],
    pub upper_teeth_width_top_cm: [f64; VocalTract::NUM_PALATE_RIBS as usize],
    pub upper_teeth_width_bottom_cm: [f64; VocalTract::NUM_PALATE_RIBS as usize],

    pub jaw_fulcrum: Point2D,
    pub jaw_rest_pos: Point2D,
    pub tooth_root_length_cm: f64,
    pub jaw_points: [Point3D; VocalTract::NUM_JAW_RIBS as usize],
    pub jaw_angle_deg: [f64; VocalTract::NUM_JAW_RIBS as usize],
    pub jaw_height_cm: [f64; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_teeth_height_cm: [f64; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_teeth_width_top_cm: [f64; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_teeth_width_bottom_cm: [f64; VocalTract::NUM_JAW_RIBS as usize],

    pub tongue_tip_radius_cm: f64,
    pub tongue_center_radius_x_cm: f64,
    pub tongue_center_radius_y_cm: f64,
    pub automatic_tongue_root_calc: bool,
    pub tongue_root_trx_slope: f64,
    pub tongue_root_trx_intercept: f64,
    pub tongue_root_try_slope: f64,
    pub tongue_root_try_intercept: f64,

    pub lips_width_cm: f64,

    pub uvula_width_cm: f64,
    pub uvula_height_cm: f64,
    pub uvula_depth_cm: f64,
    pub velum_low_points: [Point2D; (VocalTract::NUM_VELUM_RIBS - 1) as usize],
    pub velum_mid_points: [Point2D; (VocalTract::NUM_VELUM_RIBS - 1) as usize],
    pub velum_high_points: [Point2D; (VocalTract::NUM_VELUM_RIBS - 1) as usize],
    pub max_nasal_port_area_cm2: f64,

    pub pharynx_fulcrum: Point2D,
    pub pharynx_rotation_angle_deg: f64,
    pub pharynx_top_rib_y_cm: f64,
    pub pharynx_upper_depth_cm: f64,
    pub pharynx_lower_depth_cm: f64,
    pub pharynx_back_width_cm: f64,

    pub epiglottis_width_cm: f64,
    pub epiglottis_height_cm: f64,
    pub epiglottis_depth_cm: f64,
    pub epiglottis_angle_deg: f64,

    pub larynx_upper_depth_cm: f64,
    pub larynx_lower_depth_cm: f64,
    pub larynx_wide_points: [Point2D; 8],
    pub larynx_narrow_points: [Point2D; 8],

    pub piriform_fossa_length_cm: f64,
    pub piriform_fossa_volume_cm3: f64,
    pub subglottal_cavity_length_cm: f64,
    pub nasal_cavity_length_cm: f64,

    /// Factors for the intrinsic, direction-dependent velocities of the articulators.
    pub positive_velocity_factor: [f64; VocalTract::NUM_PARAMS],
    pub negative_velocity_factor: [f64; VocalTract::NUM_PARAMS],
}

/// A vocal tract shape, for example for the vowels [i], [a], [u].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub name: String,
    pub param: [f64; VocalTract::NUM_PARAMS],
}

/// A point on the center line between glottis and lips.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CenterLinePoint {
    pub point: Point2D,
    pub normal: Point2D,
    pub pos: f64,
    pub min: f64,
    pub max: f64,
    pub reserved: f64,
}

/// A tongue rib.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TongueRib {
    // The following variables must be set.
    pub point: Point2D,
    pub left_side_height: f64,
    pub right_side_height: f64,

    // The following variables are for internal use only.
    pub left: Point2D,
    pub right: Point2D,
    pub normal: Point2D,
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CrossSection {
    pub area: f64,
    pub circ: f64,
    pub pos: f64,
    pub articulator: Articulator,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TubeSection {
    pub area: f64,
    pub circ: f64,
    pub pos: f64,
    pub length: f64,
    pub articulator: Articulator,
}

/// The surfaces EMA points can be on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmaSurface {
    Tongue = 0,
    UpperCover = 1,
    LowerCover = 2,
    UpperLip = 3,
    LowerLip = 4,
}

impl EmaSurface {
    pub const NUM_EMA_SURFACES: i32 = 5;
}

/// An EMA point: always in the midsagittal plane on a surface.
#[derive(Clone, Debug, PartialEq)]
pub struct EmaPoint {
    pub name: String,
    pub ema_surface: EmaSurface,
    pub vertex_index: i32,
}

// ----------------------------------------------------------------------------
// The vocal tract.
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct VocalTract {
    pub surface: [Surface; VocalTract::NUM_SURFACES],
    pub param: [Param; VocalTract::NUM_PARAMS],
    pub anatomy: Anatomy,
    pub shapes: Vec<Shape>,
    pub ema_points: Vec<EmaPoint>,

    pub tongue_rib: [TongueRib; VocalTract::MAX_TONGUE_RIBS_GLOBAL as usize],

    // Guiding lines for the lip corners.
    pub wide_lip_corner_path: LineStrip3D,
    pub narrow_lip_corner_path: LineStrip3D,
    pub lip_corner_path: LineStrip3D,

    // Center line, cross-sections, and tube sections.
    pub center_line_length: f64,
    pub rough_center_line: [CenterLinePoint; VocalTract::NUM_CENTERLINE_POINTS as usize],
    pub center_line: [CenterLinePoint; VocalTract::NUM_CENTERLINE_POINTS as usize],
    pub cross_section: [CrossSection; VocalTract::NUM_CENTERLINE_POINTS as usize],
    pub tube_section: [TubeSection; VocalTract::NUM_TUBE_SECTIONS as usize],
    /// Plint's own (not in the C++): every length of the tube this tract gives (`get_tube`) is
    /// multiplied by this: a longer throat with the same shapes, all resonances lower by the same
    /// ratio. 1 leaves the tube as VocalTractLab makes it, to the bit.
    pub tube_length_scale: f64,

    /// Position and opening of the velo-pharyngeal port.
    pub nasal_port_pos_cm: f64,
    pub nasal_port_area_cm2: f64,

    /// Position of the incisors along the center line.
    pub incisor_pos_cm: f64,

    // Piecewise linear approximations of the outer teeth edges.
    pub upper_gums_inner_edge: [Point3D; VocalTract::NUM_JAW_RIBS as usize],
    pub upper_gums_outer_edge: [Point3D; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_gums_inner_edge: [Point3D; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_gums_outer_edge: [Point3D; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_gums_inner_edge_orig: [Point3D; VocalTract::NUM_JAW_RIBS as usize],
    pub lower_gums_outer_edge_orig: [Point3D; VocalTract::NUM_JAW_RIBS as usize],

    // Outlines used for the center line computation.
    pub upper_outline: LineStrip2D,
    pub lower_outline: LineStrip2D,
    pub tongue_outline: LineStrip2D,
    pub epiglottis_outline: LineStrip2D,

    /// For the fast intersection method.
    intersections_prepared: [bool; VocalTract::NUM_SURFACES],
    /// get_cross_profiles()'s list of cuts, kept between its calls for its memory only.
    profile_cuts: Vec<ProfileCut>,
    has_stored_control_params: bool,
    stored_control_params: [f64; VocalTract::NUM_PARAMS],
}

impl Default for VocalTract {
    fn default() -> Self {
        VocalTract::new()
    }
}

impl fmt::Display for VocalTract {
    /// operator<<: the <vocal_tract_model> element.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::new();
        self.write_to_xml(&mut s, 0);
        f.write_str(&s)
    }
}

/// The C++ (int) cast of a double, as x86 does it (see signal::double_to_int).
#[inline]
fn cpp_int(x: f64) -> i32 {
    double_to_int(x)
}

/// A unit vector in the direction of p (Point2D::normalize() on a temporary).
#[inline]
fn normalized(mut p: Point2D) -> Point2D {
    p.normalize()
}

const NUM_PROFILE_SAMPLES_U: usize = VocalTract::NUM_PROFILE_SAMPLES as usize;

/// A cut of a surface triangle with the plane of a cross-section (get_cross_profiles()).
#[derive(Clone, Copy, Debug)]
struct ProfileCut {
    p0: Point2D,
    p1: Point2D,
    n: Point2D,
    global_surface_index: usize,
}

impl VocalTract {
    pub const NUM_EPIGLOTTIS_RIBS: i32 = 4;
    pub const NUM_EPIGLOTTIS_POINTS: i32 = 5;
    pub const NUM_UVULA_RIBS: i32 = 4;
    pub const NUM_UVULA_POINTS: i32 = 5;

    pub const NUM_LARYNX_RIBS: i32 = 5;
    pub const NUM_PHARYNX_RIBS: i32 = 3;
    pub const NUM_VELUM_RIBS: i32 = 6;
    /// For both upper and lower jaw.
    pub const NUM_PALATE_RIBS: i32 = 9;
    pub const NUM_JAW_RIBS: i32 = VocalTract::NUM_PALATE_RIBS;
    pub const NUM_THROAT_RIBS: i32 = VocalTract::NUM_PHARYNX_RIBS;

    pub const NUM_UPPER_COVER_RIBS: i32 =
        VocalTract::NUM_LARYNX_RIBS
            + VocalTract::NUM_PHARYNX_RIBS
            + VocalTract::NUM_VELUM_RIBS
            + VocalTract::NUM_JAW_RIBS;
    pub const NUM_UPPER_COVER_POINTS: i32 = 6;

    pub const NUM_LOWER_COVER_RIBS: i32 =
        VocalTract::NUM_LARYNX_RIBS + VocalTract::NUM_THROAT_RIBS + VocalTract::NUM_JAW_RIBS;
    pub const NUM_LOWER_COVER_POINTS: i32 = 5;

    pub const NUM_DYNAMIC_TONGUE_RIBS: i32 = 33;
    pub const NUM_STATIC_TONGUE_RIBS: i32 = 4;
    pub const NUM_TONGUE_RIBS: i32 = VocalTract::NUM_DYNAMIC_TONGUE_RIBS + VocalTract::NUM_STATIC_TONGUE_RIBS;
    pub const NUM_TONGUE_POINTS: i32 = 11;
    pub const MAX_TONGUE_RIBS_GLOBAL: i32 = 128;

    pub const NUM_TEETH_RIBS: i32 = 3 * (VocalTract::NUM_JAW_RIBS - 1) + 1;
    pub const NUM_TEETH_POINTS: i32 = 5;

    pub const NUM_LIP_RIBS: i32 = VocalTract::NUM_JAW_RIBS;
    pub const NUM_INNER_LIP_POINTS: i32 = 5;
    pub const NUM_OUTER_LIP_POINTS: i32 = 5;
    pub const NUM_LIP_POINTS: i32 = VocalTract::NUM_INNER_LIP_POINTS + VocalTract::NUM_OUTER_LIP_POINTS;

    pub const NUM_FILL_RIBS: i32 = VocalTract::NUM_JAW_RIBS + 3;
    pub const NUM_FILL_POINTS: i32 = 4;

    pub const NUM_RADIATION_RIBS: i32 = VocalTract::NUM_LIP_RIBS + 4;
    pub const NUM_RADIATION_POINTS: i32 = 6;

    // Constants for the cross-sections.

    /// Number of points in lateral direction.
    pub const NUM_PROFILE_SAMPLES: i32 = 96;
    pub const PROFILE_LENGTH: f64 = 5.5; // cm
    pub const PROFILE_SAMPLE_LENGTH: f64 = VocalTract::PROFILE_LENGTH / VocalTract::NUM_PROFILE_SAMPLES as f64;
    pub const INVALID_PROFILE_SAMPLE: f64 = 1000000.0;
    /// cm; should not be smaller.
    pub const MIN_PROFILE_VALUE: f64 = -2.75;
    /// Must be so high that the upper cover is always intersected!
    pub const MAX_PROFILE_VALUE: f64 = 10.0;
    pub const EXTREME_PROFILE_VALUE: f64 = 1000000.0;

    // Other constants.

    pub const NUM_CENTERLINE_POINTS_EXPONENT: i32 = 7;
    pub const NUM_CENTERLINE_POINTS: i32 = (1 << VocalTract::NUM_CENTERLINE_POINTS_EXPONENT) + 1;
    pub const NUM_TUBE_SECTIONS: i32 = Tube::NUM_PHARYNX_MOUTH_SECTIONS as i32;
    /// Coupling section for the nasal cavity.
    pub const NUM_PHARYNX_SECTIONS: i32 = Tube::NUM_PHARYNX_SECTIONS as i32;
    /// Coupling section for the piriform fossa.
    pub const PIRIFORM_FOSSA_SECTION: i32 = Tube::NUM_FOSSA_SECTIONS as i32;

    // The surfaces (SurfaceIndex).
    pub const UPPER_TEETH: usize = 0;
    pub const LOWER_TEETH: usize = 1;
    pub const UPPER_COVER: usize = 2;
    pub const LOWER_COVER: usize = 3;
    pub const UPPER_LIP: usize = 4;
    pub const LOWER_LIP: usize = 5;
    pub const PALATE: usize = 6;
    pub const MANDIBLE: usize = 7;
    pub const LOWER_TEETH_ORIGINAL: usize = 8;
    pub const LOW_VELUM: usize = 9;
    pub const MID_VELUM: usize = 10;
    pub const HIGH_VELUM: usize = 11;
    pub const NARROW_LARYNX_FRONT: usize = 12;
    pub const NARROW_LARYNX_BACK: usize = 13;
    pub const WIDE_LARYNX_FRONT: usize = 14;
    pub const WIDE_LARYNX_BACK: usize = 15;
    pub const TONGUE: usize = 16;
    pub const UPPER_COVER_TWOSIDE: usize = 17;
    pub const LOWER_COVER_TWOSIDE: usize = 18;
    pub const UPPER_TEETH_TWOSIDE: usize = 19;
    pub const LOWER_TEETH_TWOSIDE: usize = 20;
    pub const UPPER_LIP_TWOSIDE: usize = 21;
    pub const LOWER_LIP_TWOSIDE: usize = 22;
    /// Fill surface between the upper and lower teeth.
    pub const LEFT_COVER: usize = 23;
    /// Fill surface between the upper and lower teeth.
    pub const RIGHT_COVER: usize = 24;
    pub const UVULA_ORIGINAL: usize = 25;
    pub const UVULA: usize = 26;
    pub const UVULA_TWOSIDE: usize = 27;
    pub const EPIGLOTTIS_ORIGINAL: usize = 28;
    pub const EPIGLOTTIS: usize = 29;
    pub const EPIGLOTTIS_TWOSIDE: usize = 30;
    pub const RADIATION: usize = 31;
    pub const NUM_SURFACES: usize = 32;

    // The parameters (ParamIndex).
    pub const HX: usize = 0;
    pub const HY: usize = 1;
    pub const JX: usize = 2;
    pub const JA: usize = 3;
    pub const LP: usize = 4;
    pub const LD: usize = 5;
    pub const VS: usize = 6;
    pub const VO: usize = 7;
    pub const TCX: usize = 8;
    pub const TCY: usize = 9;
    pub const TTX: usize = 10;
    pub const TTY: usize = 11;
    pub const TBX: usize = 12;
    pub const TBY: usize = 13;
    pub const TRX: usize = 14;
    pub const TRY: usize = 15;
    pub const TS1: usize = 16;
    pub const TS2: usize = 17;
    pub const TS3: usize = 18;
    pub const NUM_PARAMS: usize = 19;

    // ------------------------------------------------------------------------
    // Construction and initialization.
    // ------------------------------------------------------------------------

    /// A vocal tract with the default anatomy, calculated for the neutral parameters.
    pub fn new() -> Self {
        let mut vt = VocalTract {
            surface: std::array::from_fn(|_| Surface::new()),
            param: std::array::from_fn(|_| Param::default()),
            anatomy: Anatomy::default(),
            shapes: Vec::new(),
            ema_points: Vec::new(),
            tongue_rib: [TongueRib::default(); VocalTract::MAX_TONGUE_RIBS_GLOBAL as usize],
            wide_lip_corner_path: LineStrip3D::new(),
            narrow_lip_corner_path: LineStrip3D::new(),
            lip_corner_path: LineStrip3D::new(),
            center_line_length: 0.0,
            rough_center_line: [CenterLinePoint::default(); VocalTract::NUM_CENTERLINE_POINTS as usize],
            center_line: [CenterLinePoint::default(); VocalTract::NUM_CENTERLINE_POINTS as usize],
            cross_section: [CrossSection::default(); VocalTract::NUM_CENTERLINE_POINTS as usize],
            tube_section: [TubeSection::default(); VocalTract::NUM_TUBE_SECTIONS as usize],
            tube_length_scale: 1.0,
            nasal_port_pos_cm: 0.0,
            nasal_port_area_cm2: 0.0,
            incisor_pos_cm: 0.0,
            upper_gums_inner_edge: [Point3D::default(); VocalTract::NUM_JAW_RIBS as usize],
            upper_gums_outer_edge: [Point3D::default(); VocalTract::NUM_JAW_RIBS as usize],
            lower_gums_inner_edge: [Point3D::default(); VocalTract::NUM_JAW_RIBS as usize],
            lower_gums_outer_edge: [Point3D::default(); VocalTract::NUM_JAW_RIBS as usize],
            lower_gums_inner_edge_orig: [Point3D::default(); VocalTract::NUM_JAW_RIBS as usize],
            lower_gums_outer_edge_orig: [Point3D::default(); VocalTract::NUM_JAW_RIBS as usize],
            upper_outline: LineStrip2D::new(),
            lower_outline: LineStrip2D::new(),
            tongue_outline: LineStrip2D::new(),
            epiglottis_outline: LineStrip2D::new(),
            intersections_prepared: [false; VocalTract::NUM_SURFACES],
            profile_cuts: Vec::new(),
            has_stored_control_params: false,
            stored_control_params: [0.0; VocalTract::NUM_PARAMS],
        };
        vt.init();
        vt
    }

    /// VocalTract(XmlNode&): the default vocal tract, then the anatomy and shapes from the
    /// <vocal_tract_model> node.
    pub fn from_xml(xml: &XmlNode) -> Result<Self, XmlFailure> {
        let mut vt = VocalTract::new();
        vt.read_from_xml(xml)?;
        Ok(vt)
    }

    /// Initializes the vocal tract with the default anatomy (called by the constructor).
    pub fn init(&mut self) {
        // Init all surfaces.
        self.init_surface_grids();
        self.set_default_ema_points();

        // Initialize the tongue temporarily with a dummy shape.
        let tongue = &mut self.surface[VocalTract::TONGUE];
        for i in 0..tongue.num_ribs {
            for k in 0..tongue.num_rib_points {
                tongue.set_vertex(i, k, Point3D::new(-0.31, -1.02, 0.0));
            }
        }

        // Init the anatomy from the default XML string.
        match xml_parse_string(DEFAULT_ANATOMY_XML, "anatomy", None) {
            None => println!("Fatal error: No <anatomy> node!"),
            Some(node) => {
                if let Err(e) = self.read_anatomy_xml(&node) {
                    println!("Fatal error: {}", e);
                }
            }
        }

        // Calculate all (center line, area function, tube function).
        self.calculate_all();

        self.has_stored_control_params = false;
        for i in 0..VocalTract::NUM_PARAMS {
            self.stored_control_params[i] = self.param[i].neutral;
        }
    }

    /// Initializes the grids of all surfaces.
    pub fn init_surface_grids(&mut self) {
        type V = VocalTract;
        let s = &mut self.surface;

        s[V::UPPER_COVER].init(V::NUM_UPPER_COVER_RIBS, V::NUM_UPPER_COVER_POINTS);
        s[V::LOWER_COVER].init(V::NUM_LOWER_COVER_RIBS, V::NUM_LOWER_COVER_POINTS);

        s[V::UPPER_TEETH].init(V::NUM_TEETH_RIBS, V::NUM_TEETH_POINTS);
        s[V::LOWER_TEETH].init(V::NUM_TEETH_RIBS, V::NUM_TEETH_POINTS);

        s[V::UPPER_LIP].init(V::NUM_LIP_RIBS, V::NUM_LIP_POINTS);
        s[V::LOWER_LIP].init(V::NUM_LIP_RIBS, V::NUM_LIP_POINTS);

        s[V::TONGUE].init(V::NUM_TONGUE_RIBS, V::NUM_TONGUE_POINTS);

        s[V::LEFT_COVER].init(V::NUM_FILL_RIBS, V::NUM_FILL_POINTS);
        s[V::RIGHT_COVER].init(V::NUM_FILL_RIBS, V::NUM_FILL_POINTS);

        s[V::EPIGLOTTIS].init(V::NUM_EPIGLOTTIS_RIBS, V::NUM_EPIGLOTTIS_POINTS);
        s[V::UVULA].init(V::NUM_UVULA_RIBS, V::NUM_UVULA_POINTS);

        s[V::RADIATION].init(V::NUM_RADIATION_RIBS, V::NUM_RADIATION_POINTS);

        // Two-sided grids.
        s[V::UPPER_COVER_TWOSIDE].init(V::NUM_UPPER_COVER_RIBS, V::NUM_UPPER_COVER_POINTS * 2 - 1);
        s[V::LOWER_COVER_TWOSIDE].init(V::NUM_LOWER_COVER_RIBS, V::NUM_LOWER_COVER_POINTS * 2 - 1);

        s[V::UPPER_TEETH_TWOSIDE].init(V::NUM_TEETH_RIBS * 2 - 1, V::NUM_TEETH_POINTS);
        s[V::LOWER_TEETH_TWOSIDE].init(V::NUM_TEETH_RIBS * 2 - 1, V::NUM_TEETH_POINTS);

        s[V::UPPER_LIP_TWOSIDE].init(V::NUM_LIP_RIBS * 2 - 1, V::NUM_LIP_POINTS);
        s[V::LOWER_LIP_TWOSIDE].init(V::NUM_LIP_RIBS * 2 - 1, V::NUM_LIP_POINTS);

        s[V::EPIGLOTTIS_TWOSIDE].init(V::NUM_EPIGLOTTIS_RIBS, V::NUM_EPIGLOTTIS_POINTS * 2 - 1);
        s[V::UVULA_TWOSIDE].init(V::NUM_UVULA_RIBS, V::NUM_UVULA_POINTS * 2 - 1);

        // The crease angle (just needed for rendering).
        s[V::UPPER_COVER].crease_angle_deg = 170.0;
        s[V::LOWER_COVER].crease_angle_deg = 80.0;
        s[V::UPPER_TEETH].crease_angle_deg = 40.0;
        s[V::LOWER_TEETH].crease_angle_deg = 40.0;
        s[V::UPPER_LIP].crease_angle_deg = 90.0;
        s[V::LOWER_LIP].crease_angle_deg = 90.0;
        s[V::TONGUE].crease_angle_deg = 90.0;
        s[V::LEFT_COVER].crease_angle_deg = 170.0;
        s[V::RIGHT_COVER].crease_angle_deg = 170.0;
        s[V::EPIGLOTTIS].crease_angle_deg = 170.0;
        s[V::UVULA].crease_angle_deg = 170.0;

        s[V::UPPER_COVER_TWOSIDE].crease_angle_deg = 170.0;
        s[V::LOWER_COVER_TWOSIDE].crease_angle_deg = 80.0;
        s[V::UPPER_TEETH_TWOSIDE].crease_angle_deg = 40.0;
        s[V::LOWER_TEETH_TWOSIDE].crease_angle_deg = 40.0;
        s[V::UPPER_LIP_TWOSIDE].crease_angle_deg = 90.0;
        s[V::LOWER_LIP_TWOSIDE].crease_angle_deg = 90.0;
        s[V::EPIGLOTTIS_TWOSIDE].crease_angle_deg = 170.0;
        s[V::UVULA_TWOSIDE].crease_angle_deg = 170.0;

        // Swap the triangle orientation (surface normals) of some rendered surfaces.
        s[V::LOWER_COVER].swap_triangle_orientation();
        s[V::UPPER_TEETH].swap_triangle_orientation();
        s[V::UPPER_LIP].swap_triangle_orientation();
        s[V::TONGUE].swap_triangle_orientation();
        s[V::LEFT_COVER].swap_triangle_orientation();
        s[V::EPIGLOTTIS].swap_triangle_orientation();

        s[V::LOWER_COVER_TWOSIDE].swap_triangle_orientation();
        s[V::UPPER_TEETH_TWOSIDE].swap_triangle_orientation();
        s[V::UPPER_LIP_TWOSIDE].swap_triangle_orientation();

        s[V::EPIGLOTTIS_TWOSIDE].swap_triangle_orientation();

        // Surfaces that are used internally only (not for rendering).
        s[V::NARROW_LARYNX_FRONT].init(V::NUM_LARYNX_RIBS, V::NUM_LOWER_COVER_POINTS);
        s[V::NARROW_LARYNX_BACK].init(V::NUM_LARYNX_RIBS, V::NUM_UPPER_COVER_POINTS);
        s[V::WIDE_LARYNX_FRONT].init(V::NUM_LARYNX_RIBS, V::NUM_LOWER_COVER_POINTS);
        s[V::WIDE_LARYNX_BACK].init(V::NUM_LARYNX_RIBS, V::NUM_UPPER_COVER_POINTS);

        s[V::LOWER_TEETH_ORIGINAL].init(V::NUM_TEETH_RIBS, V::NUM_TEETH_POINTS);
        s[V::LOW_VELUM].init(V::NUM_VELUM_RIBS, V::NUM_UPPER_COVER_POINTS);
        s[V::MID_VELUM].init(V::NUM_VELUM_RIBS, V::NUM_UPPER_COVER_POINTS);
        s[V::HIGH_VELUM].init(V::NUM_VELUM_RIBS, V::NUM_UPPER_COVER_POINTS);
        s[V::PALATE].init(V::NUM_JAW_RIBS, V::NUM_UPPER_COVER_POINTS);

        s[V::MANDIBLE].init(V::NUM_JAW_RIBS, V::NUM_LOWER_COVER_POINTS);

        s[V::EPIGLOTTIS_ORIGINAL].init(V::NUM_EPIGLOTTIS_RIBS, V::NUM_EPIGLOTTIS_POINTS);
        s[V::UVULA_ORIGINAL].init(V::NUM_UVULA_RIBS, V::NUM_UVULA_POINTS);
    }

    /// Must be called after any of the anatomy parameters was changed.
    pub fn init_reference_surfaces(&mut self) {
        self.init_larynx();
        self.init_jaws();
        self.init_velum();
    }

    /// Initializes the larynx surfaces and the epiglottis.
    pub fn init_larynx(&mut self) {
        type V = VocalTract;
        const EPSILON: f64 = 0.000001;
        let mut d: f64;

        // Check the conditions for the larynx points.
        let mut ok = true;

        for k in 0..2 {
            let l = if k == 0 { &mut self.anatomy.larynx_narrow_points } else { &mut self.anatomy.larynx_wide_points };

            if l[0].y != l[7].y {
                l[7].y = l[0].y;
                ok = false;
            }
            if l[2].y != l[5].y {
                l[5].y = l[2].y;
                ok = false;
            }
            if l[3].y != l[4].y {
                l[4].y = l[3].y;
                ok = false;
            }

            if l[2].y < l[3].y {
                l[5].y = l[3].y;
                l[2].y = l[5].y;
                ok = false;
            }
            if l[6].y < l[5].y {
                l[6].y = l[5].y;
                ok = false;
            }
            if l[1].y < l[6].y {
                l[1].y = l[6].y;
                ok = false;
            }
            if l[0].y < l[1].y {
                l[7].y = l[1].y;
                l[0].y = l[7].y;
                ok = false;
            }

            if l[7].x > l[0].x {
                l[7].x = l[0].x;
                ok = false;
            }
            if l[5].x > l[2].x {
                l[5].x = l[2].x;
                ok = false;
            }
            if l[4].x > l[3].x {
                l[4].x = l[3].x;
                ok = false;
            }
        }
        if !ok {
            println!(
                "Attention: The larynx points defined in the anatomy structure do not obey \
                 the required conditions! The conditions were enforced at runtime."
            );
        }

        // Go through all ribs.
        let mut c = [Point3D::default(); 3];
        let w = [1.0, 0.7, 1.0];
        let mut curve = BezierCurve3D::new();
        const NLR: usize = VocalTract::NUM_LARYNX_RIBS as usize;
        let mut y = [0.0; NLR]; // y-coord. of the current rib
        let mut xl = [0.0; NLR]; // x-coord. of the current rib on the left (posterior) contour
        let mut xr = [0.0; NLR]; // x-coord. of the current rib on the right (anterior) contour
        let mut xm = [0.0; NLR]; // x-coord. of the border between the posterior and anterior part
        let mut zm = [0.0; NLR]; // leftmost z-coord. of the current rib

        for k in 0..2 {
            let l = if k == 0 { self.anatomy.larynx_narrow_points } else { self.anatomy.larynx_wide_points };
            let a = &self.anatomy;

            y[0] = l[3].y;
            xl[0] = l[4].x;
            xr[0] = l[3].x;
            xm[0] = 0.5 * (xl[0] + xr[0]);
            zm[0] = -0.5 * a.larynx_lower_depth_cm;

            y[1] = l[2].y;
            xl[1] = l[5].x;
            xr[1] = l[2].x;
            xm[1] = 0.5 * (xl[1] + xr[1]);
            zm[1] = -0.5 * a.larynx_upper_depth_cm;

            y[2] = l[6].y;
            xl[2] = l[6].x;
            d = l[1].y - l[2].y;
            if d < EPSILON {
                d = EPSILON;
            }
            xr[2] = l[2].x + (l[1].x - l[2].x) * (l[6].y - l[2].y) / d;
            xm[2] = 0.25 * xl[2] + 0.75 * xr[2];
            zm[2] = -0.5 * a.pharynx_lower_depth_cm;

            y[3] = l[1].y;
            d = l[7].y - l[6].y;
            if d < EPSILON {
                d = EPSILON;
            }
            xl[3] = l[6].x + (l[7].x - l[6].x) * (l[1].y - l[6].y) / d;
            xr[3] = l[1].x;
            xm[3] = 0.2 * xl[3] + 0.8 * xr[3];
            zm[3] = -0.5 * a.pharynx_lower_depth_cm;

            y[4] = l[0].y;
            xl[4] = l[7].x;
            xr[4] = l[0].x;
            xm[4] = 0.5 * (xl[4] + xr[4]);
            zm[4] = -0.5 * a.pharynx_lower_depth_cm;

            // Model the ribs with quarter ellipses.
            for i in 0..V::NUM_LARYNX_RIBS {
                let iu = i as usize;

                // Larynx back side.
                let s = if k == 0 { V::NARROW_LARYNX_BACK } else { V::WIDE_LARYNX_BACK };

                c[0].set(xm[iu], y[iu], zm[iu]);
                c[1].set(xl[iu], y[iu], zm[iu]);
                c[2].set(xl[iu], y[iu], 0.0);
                curve.set_points_weighted(3, Some(&c), Some(&w));

                for j in 0..V::NUM_UPPER_COVER_POINTS {
                    d = curve.get_uniform_param(j as f64 / (V::NUM_UPPER_COVER_POINTS - 1) as f64);
                    let p = curve.get_point(d);
                    self.surface[s].set_vertex(i, j, p);
                }

                // Larynx front side.
                let s = if k == 0 { V::NARROW_LARYNX_FRONT } else { V::WIDE_LARYNX_FRONT };

                c[0].set(xm[iu], y[iu], zm[iu]);
                c[1].set(xr[iu], y[iu], zm[iu]);
                c[2].set(xr[iu], y[iu], 0.0);
                curve.set_points_weighted(3, Some(&c), Some(&w));

                for j in 0..V::NUM_LOWER_COVER_POINTS {
                    d = curve.get_uniform_param(j as f64 / (V::NUM_LOWER_COVER_POINTS - 1) as f64);
                    let p = curve.get_point(d);
                    self.surface[s].set_vertex(i, j, p);
                }
            }
        }

        // The epiglottis.
        let width = self.anatomy.epiglottis_width_cm;
        let height = self.anatomy.epiglottis_height_cm;
        let depth = self.anatomy.epiglottis_depth_cm;
        let mut p = [Point3D::default(); V::NUM_EPIGLOTTIS_POINTS as usize];
        let s = &mut self.surface[V::EPIGLOTTIS_ORIGINAL];

        // Ribs 0, 1 and 2.
        d = 0.0;
        p[0].set(0.0, d, 0.0);
        p[1].set(-0.25 * width, d, -0.75 * 0.5 * depth);
        p[2].set(-0.5 * width, d, -0.5 * depth);
        p[3].set(-width, d, -0.75 * 0.5 * depth);
        p[4].set(-width, d, 0.0);
        for i in 0..V::NUM_EPIGLOTTIS_POINTS {
            let q = &mut p[i as usize];
            q.y = 0.0;
            s.set_vertex(0, i, *q);
            q.y = 0.25 * height;
            s.set_vertex(1, i, *q);
            q.y = 0.75 * height;
            s.set_vertex(2, i, *q);
        }

        // Rib 3.
        d = height;
        p[0].set(-0.5 * width, d, 0.0);
        p[1].set(-0.5 * width, d, -0.75 * 0.5 * depth);
        p[2].set(-0.5 * width, d, -0.75 * 0.5 * depth);
        p[3].set(-0.5 * width, d, -0.75 * 0.5 * depth);
        p[4].set(-0.5 * width, d, 0.0);
        for i in 0..V::NUM_EPIGLOTTIS_POINTS {
            s.set_vertex(3, i, p[i as usize]);
        }
    }

    /// Initializes the hard palate, the mandible and the teeth rows.
    pub fn init_jaws(&mut self) {
        type V = VocalTract;
        const MIN_ANGLE_DEG: f64 = 0.000001;
        const MAX_ANGLE_DEG: f64 = 89.999999;
        const NTR: usize = VocalTract::NUM_TEETH_RIBS as usize;
        let mut curve = BezierCurve3D::new();
        let mut c = [Point3D::default(); 3];
        let mut w = [1.0, 1.0, 1.0];
        let mut q: Point3D;
        let mut angle_deg: f64;
        let mut height_cm: f64;
        let mut u: f64;
        let mut t: f64;
        let mut th = [0.0; NTR]; // teeth height
        let mut ttw = [0.0; NTR]; // teeth top width
        let mut tbw = [0.0; NTR]; // teeth bottom width
        let mut tp = [Point3D::default(); NTR]; // point 0 of the teeth ribs (connection to the jaw)
        let mut tn = [Point3D::default(); NTR]; // teeth normal in the xz-plane, to the outside of the mouth
        let mut bottom_x: f64;
        let mut delta: f64;
        let a = self.anatomy;

        // The upper and lower jaw.
        for i in 0..V::NUM_JAW_RIBS {
            let iu = i as usize;

            // The rib of the upper jaw.
            c[0] = a.palate_points[iu];

            height_cm = a.palate_height_cm[iu];
            angle_deg = a.palate_angle_deg[iu];
            if angle_deg < MIN_ANGLE_DEG {
                angle_deg = MIN_ANGLE_DEG;
            }
            if angle_deg > MAX_ANGLE_DEG {
                angle_deg = MAX_ANGLE_DEG;
            }

            c[1].x = c[0].x;
            c[1].y = height_cm;
            c[1].z = c[0].z + height_cm / (angle_deg * M_PI / 180.0).tan();
            if c[1].z > 0.0 {
                c[1].z = 0.0;
            }

            c[2].x = c[0].x;
            c[2].y = height_cm;
            c[2].z = 0.0;

            w[0] = 1.0;
            w[1] = 1.0;
            w[2] = 1.0;
            curve.set_points_weighted(3, Some(&c), Some(&w));

            for j in 0..V::NUM_UPPER_COVER_POINTS {
                u = curve.get_uniform_param(j as f64 / (V::NUM_UPPER_COVER_POINTS - 1) as f64);
                q = curve.get_point(u);
                self.surface[V::PALATE].set_vertex(i, j, q);
            }

            // The rib of the lower jaw.
            c[0] = a.jaw_points[iu];

            height_cm = a.jaw_height_cm[iu];
            angle_deg = a.jaw_angle_deg[iu];
            if angle_deg < MIN_ANGLE_DEG {
                angle_deg = MIN_ANGLE_DEG;
            }
            if angle_deg > MAX_ANGLE_DEG {
                angle_deg = MAX_ANGLE_DEG;
            }

            // Make the most posterior jaw rib(s) a bit oblique.
            delta = (a.jaw_points[8].x - a.jaw_points[0].x) * 1.0 / 4.5;
            if c[0].x - a.jaw_points[0].x < delta {
                bottom_x = a.jaw_points[0].x + delta;
            } else {
                bottom_x = c[0].x;
            }

            c[1].x = bottom_x;
            c[1].y = -height_cm;
            c[1].z = c[0].z + height_cm / (angle_deg * M_PI / 180.0).tan();
            if c[1].z > 0.0 {
                c[1].z = 0.0;
            }

            c[2].x = bottom_x;
            c[2].y = -height_cm;
            c[2].z = 0.0;

            w[0] = 1.0;
            w[1] = 1.0;
            w[2] = 1.0;
            curve.set_points_weighted(3, Some(&c), Some(&w));

            for j in 0..V::NUM_LOWER_COVER_POINTS {
                u = curve.get_uniform_param(j as f64 / (V::NUM_LOWER_COVER_POINTS - 1) as f64);
                q = curve.get_point(u);
                self.surface[V::MANDIBLE].set_vertex(i, j, q);
            }
        }

        // The teeth: points, normals, heights and widths along a row, from the jaw points and
        // the teeth data of the upper (palate) or lower (jaw) row.
        const GROOVE_DEPTH: f64 = 0.15; // cm
        const NJR: usize = VocalTract::NUM_JAW_RIBS as usize;

        for row in 0..2 {
            let (pts, teeth_height, width_top, width_bottom) = if row == 0 {
                (a.palate_points, a.upper_teeth_height_cm, a.upper_teeth_width_top_cm, a.upper_teeth_width_bottom_cm)
            } else {
                (a.jaw_points, a.lower_teeth_height_cm, a.lower_teeth_width_top_cm, a.lower_teeth_width_bottom_cm)
            };

            // Teeth points and teeth normals at the teeth interspaces.
            tp[0] = pts[0];
            tn[0].x = pts[1].z - pts[0].z;
            tn[0].y = 0.0;
            tn[0].z = -(pts[1].x - pts[0].x);
            tn[0].normalize();

            tp[NTR - 1] = pts[NJR - 1];
            tn[NTR - 1].set(1.0, 0.0, 0.0);

            for i in 1..NJR - 1 {
                let j = i * 3;
                tp[j] = pts[i];

                tn[j].x = pts[i + 1].z - pts[i - 1].z;
                tn[j].y = 0.0;
                tn[j].z = -(pts[i + 1].x - pts[i - 1].x);
                tn[j].normalize();
            }

            for i in 0..NJR - 1 {
                t = 0.75;

                th[i * 3 + 1] = teeth_height[i];
                ttw[i * 3 + 1] = t * width_top[i] + (1.0 - t) * width_top[i + 1];
                tbw[i * 3 + 1] = t * width_bottom[i] + (1.0 - t) * width_bottom[i + 1];
                tp[i * 3 + 1] = t * tp[i * 3] + (1.0 - t) * tp[i * 3 + 3];
                tn[i * 3 + 1] = t * tn[i * 3] + (1.0 - t) * tn[i * 3 + 3];
                tn[i * 3 + 1].normalize();

                th[i * 3 + 2] = teeth_height[i];
                ttw[i * 3 + 2] = (1.0 - t) * width_top[i] + t * width_top[i + 1];
                tbw[i * 3 + 2] = (1.0 - t) * width_bottom[i] + t * width_bottom[i + 1];
                tp[i * 3 + 2] = (1.0 - t) * tp[i * 3] + t * tp[i * 3 + 3];
                tn[i * 3 + 2] = (1.0 - t) * tn[i * 3] + t * tn[i * 3 + 3];
                tn[i * 3 + 2].normalize();

                // Make the width of teeth with height = 0 invisible.
                if teeth_height[i] == 0.0 {
                    ttw[i * 3 + 1] = 0.0;
                    tbw[i * 3 + 1] = 0.0;
                    ttw[i * 3 + 2] = 0.0;
                    tbw[i * 3 + 2] = 0.0;
                }
            }

            // Ribs at the teeth interspaces.
            t = 0.8;
            th[0] = th[1] - GROOVE_DEPTH;
            ttw[0] = 0.0;
            tbw[0] = 0.0;

            th[NTR - 1] = t * th[NTR - 2];
            ttw[NTR - 1] = t * ttw[NTR - 2];
            tbw[NTR - 1] = t * tbw[NTR - 2];

            for i in 1..NJR - 1 {
                let j = i * 3;

                if th[j - 1] < th[j + 1] {
                    th[j] = th[j - 1] - GROOVE_DEPTH;
                } else {
                    th[j] = th[j + 1] - GROOVE_DEPTH;
                }
                ttw[j] = t * 0.5 * (ttw[j - 1] + ttw[j + 1]);
                tbw[j] = t * 0.5 * (tbw[j - 1] + tbw[j + 1]);
            }

            // Create the teeth ribs.
            let teeth = if row == 0 { V::UPPER_TEETH } else { V::LOWER_TEETH_ORIGINAL };
            for i in 0..NTR {
                if ttw[i] < 0.0 {
                    ttw[i] = 0.0;
                }
                if tbw[i] < 0.0 {
                    tbw[i] = 0.0;
                }
                if th[i] < 0.0 {
                    th[i] = 0.0;
                }

                let ii = i as i32;
                let s = &mut self.surface[teeth];
                q = tp[i];
                s.set_vertex(ii, 0, q);
                s.set_vertex(ii, 4, q);

                if row == 0 {
                    q = tp[i] + tn[i] * (ttw[i] - tbw[i]);
                    q.y = -th[i];
                    s.set_vertex(ii, 1, q);

                    q = tp[i] + tn[i] * ttw[i];
                    q.y = -th[i];
                    s.set_vertex(ii, 2, q);
                } else {
                    q = tp[i] + tn[i] * (tbw[i] - ttw[i]);
                    q.y = th[i];
                    s.set_vertex(ii, 1, q);

                    q = tp[i] + tn[i] * tbw[i];
                    q.y = th[i];
                    s.set_vertex(ii, 2, q);
                }
                q.y = 0.0;
                s.set_vertex(ii, 3, q);
            }

            // Rough approximation of the upper and lower outer edge of the teeth.
            for i in 0..NJR {
                if row == 0 {
                    self.upper_gums_inner_edge[i] = a.palate_points[i];
                    self.upper_gums_outer_edge[i] = a.palate_points[i] + a.upper_teeth_width_top_cm[i] * tn[3 * i];
                } else {
                    self.lower_gums_inner_edge_orig[i] = a.jaw_points[i];
                    self.lower_gums_outer_edge_orig[i] = a.jaw_points[i] + a.lower_teeth_width_bottom_cm[i] * tn[3 * i];
                }
            }
        }

        // The line along which the mouth corner may move.
        self.wide_lip_corner_path.reset(0);
        self.narrow_lip_corner_path.reset(0);

        // Outer teeth edge points from the posterior side of the second premolar to the gap
        // between the outer incisor and the corner tooth.
        for i in 4..=6 {
            q = self.upper_gums_outer_edge[i];
            q.y = 0.0;
            self.wide_lip_corner_path.add_point(q, 1.0);
            self.narrow_lip_corner_path.add_point(q, 1.0);
        }

        // 1 cm in front of the upper incisors.
        let palate_length = a.palate_points[8].x - a.palate_points[0].x;
        let palate_depth = -2.0 * a.palate_points[0].z;

        let lip_protrusion = 1.0 * palate_length / 4.5; // = 1 cm for a palate length of 4.5 cm
        let lip_front_min_z = -1.0 * palate_depth / 4.6; // reference palate depth = 4.6 cm
        let lip_front_max_z = -0.4 * palate_depth / 4.6;

        let max_lip_corner_x = self.upper_gums_outer_edge[8].x + lip_protrusion;

        self.wide_lip_corner_path.add_point(Point3D::new(max_lip_corner_x, 0.0, lip_front_min_z), 1.0);
        self.narrow_lip_corner_path.add_point(Point3D::new(max_lip_corner_x, 0.0, lip_front_max_z), 1.0);
    }

    /// Initializes the three states of the velum and the uvula.
    pub fn init_velum(&mut self) {
        type V = VocalTract;
        let mut t: f64;
        let mut u: f64;
        let mut c = [Point3D::default(); 3]; // control points of the Bezier curve of a rib
        let w = [1.0, 1.0, 1.0];
        let mut curve = BezierCurve3D::new();
        let mut q: Point3D;
        let mut posterior_end_point = Point3D::default();
        let mut anterior_end_point = Point3D::default();
        let a = self.anatomy;

        // The z-coord. of the middle point of the square splines that form the ribs is
        // interpolated linearly between sourceZ and targetZ.
        let source_z = -0.5 * a.pharynx_upper_depth_cm;
        t = a.palate_angle_deg[0];
        if t <= 0.00001 {
            t = 0.00001;
        }
        if t > 89.99999 {
            t = 89.99999;
        }
        let target_z = a.palate_points[0].z + a.palate_height_cm[1] / (t * M_PI / 180.0).tan();

        // The posterior (where the velum and the pharynx back wall meet) and anterior (on the
        // posterior maxillary plane; x=0) lower end points.
        posterior_end_point.x = self.get_pharynx_back_x(a.pharynx_top_rib_y_cm) + a.pharynx_back_width_cm;
        posterior_end_point.y = a.pharynx_top_rib_y_cm;
        posterior_end_point.z = -0.5 * a.pharynx_upper_depth_cm;

        anterior_end_point.x = 0.0;
        anterior_end_point.y = 0.0;
        anterior_end_point.z = a.palate_points[0].z;

        // Go through all velum ribs.
        for i in 0..V::NUM_VELUM_RIBS {
            if i == 0 {
                c[0] = posterior_end_point;
            } else {
                t = (i - 1) as f64 / (V::NUM_VELUM_RIBS - 2) as f64;
                c[0] = (1.0 - t) * posterior_end_point + t * anterior_end_point;
            }

            t = i as f64 / (V::NUM_VELUM_RIBS - 1) as f64;

            // The low, mid and high velum states.
            for (state, points) in [
                (V::LOW_VELUM, a.velum_low_points),
                (V::MID_VELUM, a.velum_mid_points),
                (V::HIGH_VELUM, a.velum_high_points),
            ] {
                if i == 0 {
                    c[2].x = self.get_pharynx_back_x(points[0].y);
                    c[2].y = points[0].y;
                } else {
                    c[2] = points[(i - 1) as usize].to_point3d();
                }
                c[2].z = 0.0;

                c[1].x = c[2].x;
                c[1].y = c[2].y;
                c[1].z = (1.0 - t) * source_z + t * target_z;

                curve.set_points_weighted(3, Some(&c), Some(&w));

                for j in 0..V::NUM_UPPER_COVER_POINTS {
                    u = j as f64 / (V::NUM_UPPER_COVER_POINTS - 1) as f64;
                    u = curve.get_uniform_param(u);
                    q = curve.get_point(u);
                    self.surface[state].set_vertex(i, j, q);
                }
            }
        }

        // The uvula.
        let width = a.uvula_width_cm;
        let height = a.uvula_height_cm;
        let depth = a.uvula_depth_cm;
        let mut p = Point3D::default();
        let s = &mut self.surface[V::UVULA_ORIGINAL];

        // Ribs 0 and 1.
        for i in 0..V::NUM_UVULA_POINTS {
            t = M_PI * i as f64 / (V::NUM_UVULA_POINTS - 1) as f64;
            p.set(0.5 * width * t.cos() - 0.5 * width, 0.0, -0.5 * depth * t.sin());
            s.set_vertex(0, i, p);
            p.y = -0.5 * height;
            s.set_vertex(1, i, p);
        }

        // Rib 2.
        for i in 0..V::NUM_UVULA_POINTS {
            t = M_PI * i as f64 / (V::NUM_UVULA_POINTS - 1) as f64;
            p.set(0.75 * 0.5 * width * t.cos() - 0.5 * width, -0.75 * height, -0.75 * 0.5 * depth * t.sin());
            s.set_vertex(2, i, p);
        }

        // Rib 3.
        for i in 0..V::NUM_UVULA_POINTS {
            p.set(-0.5 * width, -height, 0.0);
            s.set_vertex(3, i, p);
        }
    }

    /// Puts the EMA points at their default positions.
    pub fn set_default_ema_points(&mut self) {
        self.ema_points.clear();
        let points = [
            ("TB", EmaSurface::Tongue, 10),
            ("TM", EmaSurface::Tongue, 20),
            ("TT", EmaSurface::Tongue, 30),
            ("UL", EmaSurface::UpperLip, VocalTract::NUM_LIP_POINTS - 1),
            ("LL", EmaSurface::LowerLip, VocalTract::NUM_LIP_POINTS - 1),
            ("JAW", EmaSurface::LowerCover, VocalTract::NUM_LOWER_COVER_RIBS - 1),
        ];
        for (name, ema_surface, vertex_index) in points {
            self.ema_points.push(EmaPoint { name: name.to_string(), ema_surface, vertex_index });
        }
    }

    /// The 3D coordinates of the given EMA point.
    pub fn get_ema_point_coord(&self, index: i32) -> Point3D {
        let mut p = Point3D::new(0.0, 0.0, 0.0);

        if (index < 0) || (index >= self.ema_points.len() as i32) {
            return p;
        }

        let e = &self.ema_points[index as usize];
        let mut i = e.vertex_index;

        match e.ema_surface {
            EmaSurface::Tongue | EmaSurface::UpperCover | EmaSurface::LowerCover => {
                let s = match e.ema_surface {
                    EmaSurface::Tongue => &self.surface[VocalTract::TONGUE],
                    EmaSurface::UpperCover => &self.surface[VocalTract::UPPER_COVER_TWOSIDE],
                    _ => &self.surface[VocalTract::LOWER_COVER_TWOSIDE],
                };
                if i < 0 {
                    i = 0;
                }
                if i >= s.num_ribs {
                    i = s.num_ribs - 1;
                }
                p = s.get_vertex(i, s.num_rib_points / 2);
            }
            EmaSurface::UpperLip | EmaSurface::LowerLip => {
                let s = if e.ema_surface == EmaSurface::UpperLip {
                    &self.surface[VocalTract::UPPER_LIP_TWOSIDE]
                } else {
                    &self.surface[VocalTract::LOWER_LIP_TWOSIDE]
                };
                if i < 0 {
                    i = 0;
                }
                if i >= s.num_rib_points {
                    i = s.num_rib_points - 1;
                }
                p = s.get_vertex(s.num_ribs / 2, i);
            }
        }

        p
    }

    /// The minimum and maximum vertex index for the given EMA surface (None for an invalid
    /// surface, where the C++ leaves *min and *max untouched).
    pub fn get_ema_surface_vertex_range(&self, ema_surface: i32) -> Option<(i32, i32)> {
        if (ema_surface < 0) || (ema_surface >= EmaSurface::NUM_EMA_SURFACES) {
            return None;
        }
        let range = match ema_surface {
            0 => (0, self.surface[VocalTract::TONGUE].num_ribs - 1),
            1 => (0, self.surface[VocalTract::UPPER_COVER_TWOSIDE].num_ribs - 1),
            2 => (0, self.surface[VocalTract::LOWER_COVER_TWOSIDE].num_ribs - 1),
            3 => (0, self.surface[VocalTract::UPPER_LIP_TWOSIDE].num_rib_points - 1),
            _ => (0, self.surface[VocalTract::LOWER_LIP_TWOSIDE].num_rib_points - 1),
        };
        Some(range)
    }

    // ------------------------------------------------------------------------
    // Reading and writing the anatomy and the shapes from/to XML.
    // ------------------------------------------------------------------------

    /// Reads the anatomy from the <anatomy> element. On an error the anatomy is left as far as
    /// it was read, and the reference surfaces are not recalculated (as in the C++).
    pub fn read_anatomy_xml(&mut self, anatomy_node: &XmlNode) -> Result<(), XmlFailure> {
        // What the C++ catch(...) makes of an exception that is not a std::string.
        fn unknown() -> XmlFailure {
            XmlFailure::Message("Unknown error occured in readAnatomyNode().".to_string())
        }
        fn child<'a>(node: &'a XmlNode, name: &str) -> Result<&'a XmlNode, XmlFailure> {
            XmlHelper::get_child_node(node, name, 0).map_err(XmlFailure::Message)
        }
        fn pass(e: XmlFailure) -> XmlFailure {
            match e {
                XmlFailure::Message(m) => XmlFailure::Message(m),
                XmlFailure::Exception(_) => unknown(),
            }
        }
        fn rd(node: &XmlNode, name: &str) -> Result<f64, XmlFailure> {
            XmlHelper::read_attribute_double(node, name).map_err(pass)
        }
        fn ri(node: &XmlNode, name: &str) -> Result<i32, XmlFailure> {
            XmlHelper::read_attribute_int(node, name).map_err(pass)
        }
        fn rs(node: &XmlNode, name: &str) -> Result<String, XmlFailure> {
            XmlHelper::read_attribute_string(node, name).map_err(pass)
        }
        // The "points" attribute of a node read into the given points with `is >> x >> y`.
        fn read_points(node: &XmlNode, points: &mut [Point2D]) -> Result<(), XmlFailure> {
            let number_string = rs(node, "points")?;
            let mut is = NumberStream::new(&number_string);
            for p in points.iter_mut() {
                is.read(&mut p.x);
                if is.eof {
                    return Err(XmlFailure::Message(format!(
                        "There are not enough point coordinates in the 'points' attribute of the <{}> tag!",
                        node.name
                    )));
                }
                is.read(&mut p.y);
            }
            Ok(())
        }

        let a = &mut self.anatomy;

        // The palate.
        let section_node = child(anatomy_node, "palate")?;
        for i in 0..VocalTract::NUM_PALATE_RIBS as usize {
            let node = child(section_node, &format!("p{}", i))?;

            a.palate_points[i].x = rd(node, "x")?;
            a.palate_points[i].y = 0.0;
            a.palate_points[i].z = rd(node, "z")?;

            a.upper_teeth_height_cm[i] = rd(node, "teeth_height")?;
            a.upper_teeth_width_top_cm[i] = rd(node, "top_teeth_width")?;
            a.upper_teeth_width_bottom_cm[i] = rd(node, "bottom_teeth_width")?;
            a.palate_height_cm[i] = rd(node, "palate_height")?;
            a.palate_angle_deg[i] = rd(node, "palate_angle_deg")?;
        }

        // The jaw.
        let section_node = child(anatomy_node, "jaw")?;
        a.jaw_fulcrum.x = rd(section_node, "fulcrum_x")?;
        a.jaw_fulcrum.y = rd(section_node, "fulcrum_y")?;
        a.jaw_rest_pos.x = rd(section_node, "rest_pos_x")?;
        a.jaw_rest_pos.y = rd(section_node, "rest_pos_y")?;
        a.tooth_root_length_cm = rd(section_node, "tooth_root_length")?;

        for i in 0..VocalTract::NUM_JAW_RIBS as usize {
            let node = child(section_node, &format!("p{}", i))?;

            a.jaw_points[i].x = rd(node, "x")?;
            a.jaw_points[i].y = 0.0;
            a.jaw_points[i].z = rd(node, "z")?;

            a.lower_teeth_height_cm[i] = rd(node, "teeth_height")?;
            a.lower_teeth_width_top_cm[i] = rd(node, "top_teeth_width")?;
            a.lower_teeth_width_bottom_cm[i] = rd(node, "bottom_teeth_width")?;
            a.jaw_height_cm[i] = rd(node, "jaw_height")?;
            a.jaw_angle_deg[i] = rd(node, "jaw_angle_deg")?;
        }

        // The tongue.
        let section_node = child(anatomy_node, "tongue")?;

        let node = child(section_node, "tip")?;
        a.tongue_tip_radius_cm = rd(node, "radius")?;

        let node = child(section_node, "body")?;
        a.tongue_center_radius_x_cm = rd(node, "radius_x")?;
        a.tongue_center_radius_y_cm = rd(node, "radius_y")?;

        let node = child(section_node, "root")?;
        let k = ri(node, "automatic_calc")?;
        a.automatic_tongue_root_calc = k != 0;

        a.tongue_root_trx_slope = rd(node, "trx_slope")?;
        a.tongue_root_trx_intercept = rd(node, "trx_intercept")?;
        a.tongue_root_try_slope = rd(node, "try_slope")?;
        a.tongue_root_try_intercept = rd(node, "try_intercept")?;

        // The lips.
        let section_node = child(anatomy_node, "lips")?;
        a.lips_width_cm = rd(section_node, "width")?;

        // The velum.
        let section_node = child(anatomy_node, "velum")?;
        a.uvula_width_cm = rd(section_node, "uvula_width")?;
        a.uvula_height_cm = rd(section_node, "uvula_height")?;
        a.uvula_depth_cm = rd(section_node, "uvula_depth")?;
        a.max_nasal_port_area_cm2 = rd(section_node, "max_nasal_port_area")?;

        read_points(child(section_node, "low")?, &mut a.velum_low_points)?;
        read_points(child(section_node, "mid")?, &mut a.velum_mid_points)?;
        read_points(child(section_node, "high")?, &mut a.velum_high_points)?;

        // The pharynx.
        let section_node = child(anatomy_node, "pharynx")?;
        a.pharynx_fulcrum.x = rd(section_node, "fulcrum_x")?;
        a.pharynx_fulcrum.y = rd(section_node, "fulcrum_y")?;
        a.pharynx_rotation_angle_deg = rd(section_node, "rotation_angle_deg")?;
        a.pharynx_top_rib_y_cm = rd(section_node, "top_rib_y")?;
        a.pharynx_upper_depth_cm = rd(section_node, "upper_depth")?;
        a.pharynx_lower_depth_cm = rd(section_node, "lower_depth")?;
        a.pharynx_back_width_cm = rd(section_node, "back_side_width")?;

        // The larynx.
        let section_node = child(anatomy_node, "larynx")?;
        a.larynx_upper_depth_cm = rd(section_node, "upper_depth")?;
        a.larynx_lower_depth_cm = rd(section_node, "lower_depth")?;
        a.epiglottis_width_cm = rd(section_node, "epiglottis_width")?;
        a.epiglottis_height_cm = rd(section_node, "epiglottis_height")?;
        a.epiglottis_depth_cm = rd(section_node, "epiglottis_depth")?;
        a.epiglottis_angle_deg = rd(section_node, "epiglottis_angle_deg")?;

        read_points(child(section_node, "narrow")?, &mut a.larynx_narrow_points)?;
        read_points(child(section_node, "wide")?, &mut a.larynx_wide_points)?;

        // The piriform fossa.
        let section_node = child(anatomy_node, "piriform_fossa")?;
        a.piriform_fossa_length_cm = rd(section_node, "length")?;
        a.piriform_fossa_volume_cm3 = rd(section_node, "volume")?;

        // The subglottal cavity.
        let section_node = child(anatomy_node, "subglottal_cavity")?;
        a.subglottal_cavity_length_cm = rd(section_node, "length")?;

        // The nasal cavity.
        let section_node = child(anatomy_node, "nasal_cavity")?;
        a.nasal_cavity_length_cm = rd(section_node, "length")?;

        // The parameter short names, min, max, and neutral values, and the intrinsic velocity
        // factors.
        let num_param_nodes = anatomy_node.num_child_elements("param");
        let mut param_read = [false; VocalTract::NUM_PARAMS];

        for i in 0..num_param_nodes {
            let node = match anatomy_node.get_child_element("param", i) {
                Some(n) => n,
                None => return Err(XmlFailure::Message("One of the <param> tags is empty!".to_string())),
            };

            let m = ri(node, "index")?;
            if (m < 0) || (m >= VocalTract::NUM_PARAMS as i32) {
                return Err(XmlFailure::Message(format!("Invalid index in the element <{}> (out of range)", node.name)));
            }
            let m = m as usize;
            param_read[m] = true; // mark this parameter as read

            let p = &mut self.param[m];
            p.name = rs(node, "name")?;
            p.description = rs(node, "description")?;
            p.unit = rs(node, "unit")?;
            p.min = rd(node, "min")?;
            p.max = rd(node, "max")?;
            p.neutral = rd(node, "neutral")?;
            self.anatomy.positive_velocity_factor[m] = rd(node, "positive_velocity_factor")?;
            self.anatomy.negative_velocity_factor[m] = rd(node, "negative_velocity_factor")?;

            // The current parameter values are the neutral values.
            let p = &mut self.param[m];
            p.x = p.neutral;
            p.limited_x = p.neutral;
        }

        // All parameters must have been read.
        if param_read.iter().any(|&r| !r) {
            // C++: throws a const char*, which its catch(...) turns into this message.
            return Err(unknown());
        }

        // Pre-calculate some surfaces from the anatomy.
        self.init_reference_surfaces();
        Ok(())
    }

    /// Reads the list of vocal tract shapes from the <shapes> element. A missing "name" or
    /// "value" attribute of a <param> is an XmlFailure::Exception (an XmlException in the C++).
    pub fn read_shapes_xml(&mut self, shape_list_node: &XmlNode) -> Result<(), XmlFailure> {
        let mut s = Shape::default();

        // Clear the current shape list.
        self.shapes.clear();

        let num_shapes = shape_list_node.num_child_elements("shape");

        for i in 0..num_shapes {
            // Neutral parameter values for initialization.
            for k in 0..VocalTract::NUM_PARAMS {
                s.param[k] = self.param[k].neutral;
            }

            let shape_node = shape_list_node.get_child_element("shape", i).expect("counted above");

            if shape_node.has_attribute("name") {
                s.name = shape_node.get_attribute_string("name").map_err(XmlFailure::Exception)?;
            } else {
                s.name = "--".to_string();
            }

            // All parameters of the current shape.
            let num_params = shape_node.num_child_elements("param");
            for k in 0..num_params {
                let param_node = shape_node.get_child_element("param", k).expect("counted above");
                let param_name = param_node.get_attribute_string("name").map_err(XmlFailure::Exception)?;

                if let Some(n) = self.param.iter().position(|p| p.name == param_name) {
                    s.param[n] = param_node.get_attribute_double("value").map_err(XmlFailure::Exception)?;
                }
            }

            self.shapes.push(s.clone());
        }

        Ok(())
    }

    /// Reads the anatomy and the shape list from a <vocal_tract_model> node.
    pub fn read_from_xml(&mut self, node: &XmlNode) -> Result<(), XmlFailure> {
        let anatomy_node = node.get_child_element("anatomy", 0).ok_or_else(|| {
            XmlFailure::Message("[VocalTract::readFromXml()] Cannot find <anatomy> tag in XML!".to_string())
        })?;
        self.read_anatomy_xml(anatomy_node)?;

        let shape_list_node = node.get_child_element("shapes", 0).ok_or_else(|| {
            XmlFailure::Message("[VocalTract::readFromXml()] Cannot find <shapes> tag in XML!".to_string())
        })?;
        self.read_shapes_xml(shape_list_node)
    }

    /// Reads the anatomy and the shape list from a speaker file.
    pub fn read_from_xml_file(&mut self, speaker_file_name: &str) -> Result<(), XmlFailure> {
        let fail =
            |what: &str| XmlFailure::Message(format!("The file {} has no <{}> element!", speaker_file_name, what));

        let root_node = xml_parse_file(speaker_file_name, "speaker", None)
            .ok_or_else(|| XmlFailure::Message(format!("Error parsing the file {}.", speaker_file_name)))?;

        let vocal_tract_node =
            root_node.get_child_element("vocal_tract_model", 0).ok_or_else(|| fail("vocal_tract_model"))?;

        let anatomy_node = vocal_tract_node.get_child_element("anatomy", 0).ok_or_else(|| fail("anatomy"))?;
        self.read_anatomy_xml(anatomy_node)?;

        let shape_list_node = vocal_tract_node.get_child_element("shapes", 0).ok_or_else(|| fail("shapes"))?;
        self.read_shapes_xml(shape_list_node)
    }

    /// Writes the anatomy as an <anatomy> element.
    pub fn write_anatomy_xml(&self, os: &mut String, mut indent: i32) {
        let a = &self.anatomy;
        let pad = |n: i32| " ".repeat(n.max(0) as usize);
        let f4 = |x: f64| cpp_fixed(x, 4);
        let f3 = |x: f64| cpp_fixed(x, 3);
        // os << x after setprecision(4).
        let g4 = |x: f64| cpp_general(x, 4);

        os.push_str(&format!("{}<anatomy>\n", pad(indent)));
        indent += 2;

        // The palate.
        os.push_str(&format!("{}<palate>\n", pad(indent)));
        indent += 2;

        for i in 0..VocalTract::NUM_PALATE_RIBS as usize {
            os.push_str(&format!(
                "{}<p{} x=\"{}\" z=\"{}\" teeth_height=\"{}\" top_teeth_width=\"{}\" bottom_teeth_width=\"{}\" \
                 palate_height=\"{}\" palate_angle_deg=\"{}\"/>\n",
                pad(indent),
                i,
                f4(a.palate_points[i].x),
                f4(a.palate_points[i].z),
                f4(a.upper_teeth_height_cm[i]),
                f4(a.upper_teeth_width_top_cm[i]),
                f4(a.upper_teeth_width_bottom_cm[i]),
                f4(a.palate_height_cm[i]),
                f4(a.palate_angle_deg[i])
            ));
        }

        indent -= 2;
        os.push_str(&format!("{}</palate>\n", pad(indent)));

        // The jaw.
        os.push_str(&format!(
            "{}<jaw fulcrum_x=\"{}\" fulcrum_y=\"{}\" rest_pos_x=\"{}\" rest_pos_y=\"{}\" tooth_root_length=\"{}\">\n",
            pad(indent),
            f4(a.jaw_fulcrum.x),
            f4(a.jaw_fulcrum.y),
            f4(a.jaw_rest_pos.x),
            f4(a.jaw_rest_pos.y),
            f4(a.tooth_root_length_cm)
        ));
        indent += 2;

        for i in 0..VocalTract::NUM_PALATE_RIBS as usize {
            os.push_str(&format!(
                "{}<p{} x=\"{}\" z=\"{}\" teeth_height=\"{}\" top_teeth_width=\"{}\" bottom_teeth_width=\"{}\" \
                 jaw_height=\"{}\" jaw_angle_deg=\"{}\"/>\n",
                pad(indent),
                i,
                f4(a.jaw_points[i].x),
                f4(a.jaw_points[i].z),
                f4(a.lower_teeth_height_cm[i]),
                f4(a.lower_teeth_width_top_cm[i]),
                f4(a.lower_teeth_width_bottom_cm[i]),
                f4(a.jaw_height_cm[i]),
                f4(a.jaw_angle_deg[i])
            ));
        }

        indent -= 2;
        os.push_str(&format!("{}</jaw>\n", pad(indent)));

        // The lips.
        os.push_str(&format!("{}<lips width=\"{}\"/>\n", pad(indent), f4(a.lips_width_cm)));

        // The tongue.
        os.push_str(&format!("{}<tongue>\n", pad(indent)));
        indent += 2;

        os.push_str(&format!("{}<tip radius=\"{}\"/>\n", pad(indent), f4(a.tongue_tip_radius_cm)));
        os.push_str(&format!(
            "{}<body radius_x=\"{}\" radius_y=\"{}\"/>\n",
            pad(indent),
            f4(a.tongue_center_radius_x_cm),
            f4(a.tongue_center_radius_y_cm)
        ));
        os.push_str(&format!(
            "{}<root automatic_calc=\"{}\" trx_slope=\"{}\" trx_intercept=\"{}\" try_slope=\"{}\" \
             try_intercept=\"{}\"/>\n",
            pad(indent),
            a.automatic_tongue_root_calc as i32,
            f4(a.tongue_root_trx_slope),
            f4(a.tongue_root_trx_intercept),
            f4(a.tongue_root_try_slope),
            f4(a.tongue_root_try_intercept)
        ));

        indent -= 2;
        os.push_str(&format!("{}</tongue>\n", pad(indent)));

        // The velum.
        os.push_str(&format!(
            "{}<velum uvula_width=\"{}\" uvula_height=\"{}\" uvula_depth=\"{}\" max_nasal_port_area=\"{}\" >\n",
            pad(indent),
            f4(a.uvula_width_cm),
            f4(a.uvula_height_cm),
            f4(a.uvula_depth_cm),
            f4(a.max_nasal_port_area_cm2)
        ));
        indent += 2;

        let points = |os: &mut String, indent: i32, name: &str, p: &[Point2D]| {
            os.push_str(&format!("{}<{} points=\"", pad(indent), name));
            for q in p {
                os.push_str(&format!("{} {} ", g4(q.x), g4(q.y)));
            }
            os.push_str("\"/>\n");
        };

        points(os, indent, "low", &a.velum_low_points);
        points(os, indent, "mid", &a.velum_mid_points);
        points(os, indent, "high", &a.velum_high_points);

        indent -= 2;
        os.push_str(&format!("{}</velum>\n", pad(indent)));

        // The pharynx.
        os.push_str(&format!(
            "{}<pharynx fulcrum_x=\"{}\" fulcrum_y=\"{}\" rotation_angle_deg=\"{}\" top_rib_y=\"{}\" \
             upper_depth=\"{}\" lower_depth=\"{}\" back_side_width=\"{}\"/>\n",
            pad(indent),
            f4(a.pharynx_fulcrum.x),
            f4(a.pharynx_fulcrum.y),
            f4(a.pharynx_rotation_angle_deg),
            f4(a.pharynx_top_rib_y_cm),
            f4(a.pharynx_upper_depth_cm),
            f4(a.pharynx_lower_depth_cm),
            f4(a.pharynx_back_width_cm)
        ));

        // The larynx.
        os.push_str(&format!(
            "{}<larynx upper_depth=\"{}\" lower_depth=\"{}\" epiglottis_width=\"{}\" epiglottis_height=\"{}\" \
             epiglottis_depth=\"{}\" epiglottis_angle_deg=\"{}\">\n",
            pad(indent),
            f4(a.larynx_upper_depth_cm),
            f4(a.larynx_lower_depth_cm),
            f4(a.epiglottis_width_cm),
            f4(a.epiglottis_height_cm),
            f4(a.epiglottis_depth_cm),
            f4(a.epiglottis_angle_deg)
        ));
        indent += 2;

        points(os, indent, "narrow", &a.larynx_narrow_points);
        points(os, indent, "wide", &a.larynx_wide_points);

        indent -= 2;
        os.push_str(&format!("{}</larynx>\n", pad(indent)));

        // The piriform fossae, the subglottal cavity and the nasal cavity.
        os.push_str(&format!(
            "{}<piriform_fossa length=\"{}\" volume=\"{}\"/>\n",
            pad(indent),
            f4(a.piriform_fossa_length_cm),
            f4(a.piriform_fossa_volume_cm3)
        ));
        os.push_str(&format!("{}<subglottal_cavity length=\"{}\"/>\n", pad(indent), f4(a.subglottal_cavity_length_cm)));
        os.push_str(&format!("{}<nasal_cavity length=\"{}\"/>\n", pad(indent), f4(a.nasal_cavity_length_cm)));

        // The parameter definitions.
        // C++: without the "unit" attribute, which readAnatomyXml() requires, so a vocal tract
        // written here cannot be read back.
        for i in 0..VocalTract::NUM_PARAMS {
            let p = &self.param[i];
            os.push_str(&format!(
                "{}<param index=\"{}\"  name=\"{}\"  description=\"{}\"  min=\"{}\"  max=\"{}\"  neutral=\"{}\"  \
                 positive_velocity_factor=\"{}\"  negative_velocity_factor=\"{}\" />\n",
                pad(indent),
                i,
                c_str(&p.name),
                c_str(&p.description),
                f3(p.min),
                f3(p.max),
                f3(p.neutral),
                f3(a.positive_velocity_factor[i]),
                f3(a.negative_velocity_factor[i])
            ));
        }

        // The end of the <anatomy> element.
        indent -= 2;
        os.push_str(&format!("{}</anatomy>\n", pad(indent)));
    }

    /// Writes the vocal tract shapes as a <shapes> element.
    pub fn write_shapes_xml(&self, os: &mut String, mut indent: i32) {
        let pad = |n: i32| " ".repeat(n.max(0) as usize);

        os.push_str(&format!("{}<shapes>\n", pad(indent)));
        indent += 2;

        for s in self.shapes.iter() {
            os.push_str(&format!("{}<shape name=\"{}\">\n", pad(indent), s.name));
            indent += 2;

            for k in 0..VocalTract::NUM_PARAMS {
                os.push_str(&format!(
                    "{}<param name=\"{}\" value=\"{}\"/>\n",
                    pad(indent),
                    c_str(&self.param[k].name),
                    cpp_fixed(s.param[k], 4)
                ));
            }

            indent -= 2;
            os.push_str(&format!("{}</shape>\n", pad(indent)));
        }

        indent -= 2;
        os.push_str(&format!("{}</shapes>\n", pad(indent)));
    }

    /// Writes the anatomy and the shapes as a <vocal_tract_model> element.
    pub fn write_to_xml(&self, os: &mut String, mut indent: i32) {
        let pad = |n: i32| " ".repeat(n.max(0) as usize);

        os.push_str(&format!("{}<vocal_tract_model>\n", pad(indent)));
        indent += 2;

        self.write_anatomy_xml(os, indent);
        self.write_shapes_xml(os, indent);

        indent -= 2;
        os.push_str(&format!("{}</vocal_tract_model>\n", pad(indent)));
    }

    // ------------------------------------------------------------------------
    // Calculation of the surfaces, the center line and the area functions.
    // ------------------------------------------------------------------------

    /// Sets all control parameters at once.
    pub fn set_params(&mut self, control_params: &[f64]) {
        for i in 0..VocalTract::NUM_PARAMS {
            self.param[i].x = control_params[i];
        }
    }

    /// Calculates all surfaces, the center line, and the area functions.
    pub fn calculate_all(&mut self) {
        // The limited parameter values are the set values.
        for i in 0..VocalTract::NUM_PARAMS {
            self.restrict_param(i);
            self.param[i].limited_x = self.param[i].x;
        }

        self.calc_surfaces();
        self.calc_center_line();
        self.calc_cross_sections();
        self.cross_sections_to_tube_sections();
    }

    /// Calculates all surfaces of the model.
    pub fn calc_surfaces(&mut self) {
        type V = VocalTract;
        let mut p: Point3D;
        let mut q: Point3D;
        let mut r: Point3D;
        let mut a: Point3D;
        let mut vertex: Point3D;
        let mut t: f64;
        let mut x: f64;
        let mut y: f64;
        let mut z: f64;
        let dx: f64;
        let dy: f64;
        let mut cosinus: f64;
        let mut sinus: f64;
        let mut angle_rad: f64;
        let an = self.anatomy;
        let shear_coeff =
            (an.pharynx_rotation_angle_deg * M_PI / 180.0).cos() / (an.pharynx_rotation_angle_deg * M_PI / 180.0).sin();
        let mut shear_x: f64;

        // The surfaces change their shape here, so all intersections must be prepared anew.
        for i in 0..V::NUM_SURFACES {
            self.intersections_prepared[i] = false;
        }

        // Restrict the parameter values.
        for i in 0..V::NUM_PARAMS {
            self.restrict_param(i);
        }

        // Additional restrictions:
        // o HY may not be higher than the lowest point of the most posterior jaw rib.
        // o The most anterior larynx point (hyoid) may not be right of the most posterior jaw
        //   rib -> constrain HX!
        angle_rad = self.param[V::JA].x * M_PI / 180.0;
        cosinus = angle_rad.cos();
        sinus = angle_rad.sin();

        // The lowest point of the most posterior jaw rib.
        vertex = self.surface[V::MANDIBLE].get_vertex(0, V::NUM_LOWER_COVER_POINTS - 1);

        // (dx, dy) is the vertex position relative to the fulcrum before the rotation.
        dx = vertex.x + an.jaw_rest_pos.x + self.param[V::JX].x - an.jaw_fulcrum.x;
        dy = vertex.y + an.jaw_rest_pos.y - an.jaw_fulcrum.y;
        vertex.x = cosinus * dx - sinus * dy + an.jaw_fulcrum.x;
        vertex.y = sinus * dx + cosinus * dy + an.jaw_fulcrum.y;

        if self.param[V::HY].x > vertex.y {
            self.param[V::HY].limited_x = vertex.y;
        }

        p = self.surface[V::NARROW_LARYNX_FRONT].get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1);
        q = self.surface[V::WIDE_LARYNX_FRONT].get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1);

        // Horizontal offset for the larynx surfaces.
        let x_offset = self.get_pharynx_back_x(self.param[V::HY].limited_x);

        t = q.x - p.x;
        if t.abs() < 0.000001 {
            t = 0.000001;
        }
        let max_hx = (vertex.x - x_offset - p.x) / t;

        if self.param[V::HX].x > max_hx {
            self.param[V::HX].limited_x = max_hx;
        }

        // Also consider the normal allowed range.
        {
            let h = &mut self.param[V::HX];
            if h.limited_x < h.min {
                h.limited_x = h.min;
            }
            if h.limited_x > h.max {
                h.limited_x = h.max;
            }
        }

        // The upper cover is the combination of the larynx, the pharynx back side, the velum
        // and the palate.
        let mut rib = 0;

        // The larynx back side (sheared to adapt to an oblique pharynx back wall).
        t = self.param[V::HX].limited_x;
        x = self.get_pharynx_back_x(self.param[V::HY].limited_x); // horizontal offset for the larynx

        for i in 0..V::NUM_LARYNX_RIBS {
            for k in 0..V::NUM_UPPER_COVER_POINTS {
                p = self.surface[V::NARROW_LARYNX_BACK].get_vertex(i, k);
                q = self.surface[V::WIDE_LARYNX_BACK].get_vertex(i, k);
                p = p * (1.0 - t) + q * t;
                shear_x = p.y * shear_coeff;
                p.x += x + shear_x;
                p.y += self.param[V::HY].limited_x;

                self.surface[V::UPPER_COVER].set_vertex(rib, k, p);
            }
            rib += 1;
        }

        // The pharynx back side.
        const PHARYNX_X_CM: [f64; VocalTract::NUM_UPPER_COVER_POINTS as usize] = [1.0, 0.69, 0.41, 0.19, 0.05, 0.0];
        const PHARYNX_Z_CM: [f64; VocalTract::NUM_UPPER_COVER_POINTS as usize] =
            [-1.0, -0.95, -0.81, -0.59, -0.31, 0.0];

        for i in 0..V::NUM_PHARYNX_RIBS {
            t = i as f64 / (V::NUM_PHARYNX_RIBS - 1) as f64;
            let scale_z = 0.5 * ((1.0 - t) * an.pharynx_lower_depth_cm + t * an.pharynx_upper_depth_cm);
            let scale_x = an.pharynx_back_width_cm;

            t = (i + 1) as f64 / V::NUM_PHARYNX_RIBS as f64;
            y = (1.0 - t) * self.param[V::HY].limited_x + t * an.pharynx_top_rib_y_cm;
            x = self.get_pharynx_back_x(y);

            for k in 0..V::NUM_UPPER_COVER_POINTS {
                p.x = x + scale_x * PHARYNX_X_CM[k as usize];
                p.y = y;
                p.z = scale_z * PHARYNX_Z_CM[k as usize];
                self.surface[V::UPPER_COVER].set_vertex(rib, k, p);
            }
            rib += 1;
        }

        // The soft palate.

        // Relative velum shape parameter value.
        let s = (self.param[V::VS].x - self.param[V::VS].min) / (self.param[V::VS].max - self.param[V::VS].min);

        // Relative velic opening parameter value, restricted to [0, 1].
        t = self.param[V::VO].x;
        if t > 1.0 {
            t = 1.0;
        }
        if t < 0.0 {
            t = 0.0;
        }

        for i in 0..V::NUM_VELUM_RIBS {
            for k in 0..V::NUM_UPPER_COVER_POINTS {
                p = self.surface[V::HIGH_VELUM].get_vertex(i, k);
                q = self.surface[V::MID_VELUM].get_vertex(i, k);
                r = self.surface[V::LOW_VELUM].get_vertex(i, k);

                // The point between the high and mid closed shapes.
                a = (1.0 - s) * p + s * q;
                // The point between the interpolated closed and the open shape.
                a = (1.0 - t) * a + t * r;

                self.surface[V::UPPER_COVER].set_vertex(rib, k, a);
            }
            rib += 1;
        }

        // The hard palate.
        let last_velum_rib = rib - 1;

        for i in 0..V::NUM_JAW_RIBS {
            // Interpolate the y-values of the posterior hard palate ribs between their original
            // values and the most anterior velum rib.
            let factor = an.palate_points[i as usize].x / 1.2; // max. influence for 1.2 cm
            if factor < 1.0 {
                for k in 0..V::NUM_UPPER_COVER_POINTS {
                    p = self.surface[V::UPPER_COVER].get_vertex(last_velum_rib, k);
                    q = self.surface[V::PALATE].get_vertex(i, k);
                    vertex.x = q.x;
                    vertex.y = (1.0 - factor) * p.y + factor * q.y;
                    if q.x < 0.01 {
                        vertex.z = p.z;
                    } else {
                        vertex.z = q.z;
                    }
                    self.surface[V::UPPER_COVER].set_vertex(rib, k, vertex);
                }
            } else {
                for k in 0..V::NUM_UPPER_COVER_POINTS {
                    vertex = self.surface[V::PALATE].get_vertex(i, k);
                    self.surface[V::UPPER_COVER].set_vertex(rib, k, vertex);
                }
            }

            rib += 1;
        }

        // The lower cover is the combination of the larynx, the pharynx front side and the
        // lower jaw.
        rib = 0;

        // The larynx front side.
        t = self.param[V::HX].limited_x;
        x = self.get_pharynx_back_x(self.param[V::HY].limited_x);

        for i in 0..V::NUM_LARYNX_RIBS {
            for k in 0..V::NUM_LOWER_COVER_POINTS {
                p = self.surface[V::NARROW_LARYNX_FRONT].get_vertex(i, k);
                q = self.surface[V::WIDE_LARYNX_FRONT].get_vertex(i, k);
                p = p * (1.0 - t) + q * t;
                shear_x = p.y * shear_coeff;
                p.x += x + shear_x;
                p.y += self.param[V::HY].limited_x;

                self.surface[V::LOWER_COVER].set_vertex(rib, k, p);
            }
            rib += 1;
        }

        rib += V::NUM_THROAT_RIBS;

        // The mandible.
        angle_rad = self.param[V::JA].x * M_PI / 180.0;
        cosinus = angle_rad.cos();
        sinus = angle_rad.sin();
        let jx = self.param[V::JX].x;
        // The position of a point of the lower jaw after the translation and rotation.
        let rotate = |v: Point3D| -> (f64, f64, f64) {
            // (dx, dy) is the vertex position relative to the fulcrum before the rotation.
            let dx = v.x + an.jaw_rest_pos.x + jx - an.jaw_fulcrum.x;
            let dy = v.y + an.jaw_rest_pos.y - an.jaw_fulcrum.y;
            let x = cosinus * dx - sinus * dy + an.jaw_fulcrum.x;
            let y = sinus * dx + cosinus * dy + an.jaw_fulcrum.y;
            (x, y, v.z)
        };

        for i in 0..V::NUM_JAW_RIBS {
            for k in 0..V::NUM_LOWER_COVER_POINTS {
                vertex = self.surface[V::MANDIBLE].get_vertex(i, k);
                (x, y, z) = rotate(vertex);
                self.surface[V::LOWER_COVER].set_vertex_xyz(rib, k, x, y, z);
            }
            rib += 1;

            // Rotate the approximation of the lower gum edges.
            let iu = i as usize;
            (x, y, z) = rotate(self.lower_gums_outer_edge_orig[iu]);
            self.lower_gums_outer_edge[iu].set(x, y, z);

            (x, y, z) = rotate(self.lower_gums_inner_edge_orig[iu]);
            self.lower_gums_inner_edge[iu].set(x, y, z);
        }

        // The front side of the pharynx (throat).
        let mut c = [Point3D::default(); 3]; // points of the rational Bezier curve
        let weight = [1.0, 0.71, 1.0];
        let mut curve = BezierCurve3D::new();

        r = self.surface[V::LOWER_COVER].get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1);
        c[2] = r;

        for i in 0..V::NUM_THROAT_RIBS {
            q = self.surface[V::UPPER_COVER].get_vertex(V::NUM_LARYNX_RIBS + i, 0);
            c[0] = q;
            c[1].set(r.x, r.y, q.z);

            curve.set_points_weighted(3, Some(&c), Some(&weight));

            for k in 0..V::NUM_LOWER_COVER_POINTS {
                q = curve.get_point(k as f64 / (V::NUM_LOWER_COVER_POINTS - 1) as f64);
                self.surface[V::LOWER_COVER].set_vertex(V::NUM_LARYNX_RIBS + i, k, q);
            }
        }

        // The lower teeth.
        for i in 0..V::NUM_TEETH_RIBS {
            for k in 0..V::NUM_TEETH_POINTS {
                vertex = self.surface[V::LOWER_TEETH_ORIGINAL].get_vertex(i, k);
                (x, y, z) = rotate(vertex);
                self.surface[V::LOWER_TEETH].set_vertex_xyz(i, k, x, y, z);
            }
        }

        // The lips (needs upperGumsOuterEdge[] and lowerGumsOuterEdge[]).
        self.calc_lips();

        // The gap between the upper and lower teeth.
        {
            let uc = V::NUM_LARYNX_RIBS + V::NUM_PHARYNX_RIBS;

            // 1st rib.
            p = self.surface[V::UPPER_COVER].get_vertex(uc, 0);
            self.surface[V::LEFT_COVER].set_vertex(0, 0, p);
            self.surface[V::LEFT_COVER].set_vertex(0, 1, p);
            p = self.surface[V::LOWER_COVER].get_vertex(uc - 1, 0);
            self.surface[V::LEFT_COVER].set_vertex(0, 2, p);
            self.surface[V::LEFT_COVER].set_vertex(0, 3, p);

            // 2nd rib.
            p = self.surface[V::UPPER_COVER].get_vertex(uc + V::NUM_VELUM_RIBS - 1, 0);
            self.surface[V::LEFT_COVER].set_vertex(1, 0, p);
            self.surface[V::LEFT_COVER].set_vertex(1, 1, p);
            p = self.surface[V::LOWER_COVER].get_vertex(uc, 0);
            self.surface[V::LEFT_COVER].set_vertex(1, 2, p);
            self.surface[V::LEFT_COVER].set_vertex(1, 3, p);

            // 3rd rib.
            p = self.surface[V::UPPER_COVER].get_vertex(uc + V::NUM_VELUM_RIBS, 0);
            self.surface[V::LEFT_COVER].set_vertex(2, 0, p);
            self.surface[V::LEFT_COVER].set_vertex(2, 1, p);
            p = self.surface[V::LOWER_COVER].get_vertex(uc, 0);
            self.surface[V::LEFT_COVER].set_vertex(2, 2, p);
            self.surface[V::LEFT_COVER].set_vertex(2, 3, p);
        }

        // The last teeth rib of the upper and lower edge of the fill surface.
        let z_lip = [self.surface[V::UPPER_LIP].get_vertex(0, 0).z, self.surface[V::LOWER_LIP].get_vertex(0, 0).z];
        let mut inner_point = Point3D::default();
        let mut outer_point = Point3D::default();

        // k = 0 -> upper gums; k = 1 -> lower gums.
        for k in 0..2 {
            let (inner_edge, outer_edge) = if k == 0 {
                (self.upper_gums_inner_edge, self.upper_gums_outer_edge)
            } else {
                (self.lower_gums_inner_edge, self.lower_gums_outer_edge)
            };

            for i in 0..(V::NUM_JAW_RIBS - 1) as usize {
                p = inner_edge[i];
                q = inner_edge[i + 1];

                let length = q.z - p.z;

                if p.z <= z_lip[k] {
                    inner_point = inner_edge[i];
                    outer_point = outer_edge[i];
                }
                if (p.z <= z_lip[k]) && (q.z >= z_lip[k]) && (length > 0.0) {
                    t = (z_lip[k] - p.z) / length;
                    inner_point = inner_edge[i] + t * (inner_edge[i + 1] - inner_edge[i]);
                    outer_point = outer_edge[i] + t * (outer_edge[i + 1] - outer_edge[i]);
                }

                let ri = 3 + i as i32;
                if k == 0 {
                    self.surface[V::LEFT_COVER].set_vertex(ri, 0, inner_point);
                    self.surface[V::LEFT_COVER].set_vertex(ri, 1, outer_point);
                } else {
                    self.surface[V::LEFT_COVER].set_vertex(ri, 2, outer_point);
                    self.surface[V::LEFT_COVER].set_vertex(ri, 3, inner_point);
                }
            }

            // The last rib of the fill surface.
            if k == 0 {
                self.surface[V::LEFT_COVER].set_vertex(V::NUM_FILL_RIBS - 1, 0, inner_point);
                self.surface[V::LEFT_COVER].set_vertex(V::NUM_FILL_RIBS - 1, 1, outer_point);
            } else {
                self.surface[V::LEFT_COVER].set_vertex(V::NUM_FILL_RIBS - 1, 2, outer_point);
                self.surface[V::LEFT_COVER].set_vertex(V::NUM_FILL_RIBS - 1, 3, inner_point);
            }
        }

        // The contours of the upper and lower cover in the midsagittal plane.
        let upper_cover_point = V::NUM_UPPER_COVER_POINTS - 1;
        let lower_cover_point = V::NUM_LOWER_COVER_POINTS - 1;
        let tongue_point = V::NUM_TONGUE_POINTS / 4; // not exactly the point in the middle
        let lip_rib = V::NUM_LIP_RIBS - 1;
        let teeth_rib = V::NUM_TEETH_RIBS - 1;

        // The upper contour.
        self.upper_outline.reset(0);
        for i in 0..V::NUM_UPPER_COVER_RIBS {
            let pt = self.surface[V::UPPER_COVER].get_vertex(i, upper_cover_point).to_point2d();
            self.upper_outline.add_point(pt);
        }
        for i in 0..V::NUM_TEETH_POINTS - 1 {
            let pt = self.surface[V::UPPER_TEETH].get_vertex(teeth_rib, i).to_point2d();
            self.upper_outline.add_point(pt);
        }
        for i in 0..V::NUM_INNER_LIP_POINTS + 2 {
            let pt = self.surface[V::UPPER_LIP].get_vertex(lip_rib, i).to_point2d();
            self.upper_outline.add_point(pt);
        }

        // Delete the last (wrapped) points.
        while self.upper_outline.get_control_point(self.upper_outline.get_num_points() - 1).x
            <= self.upper_outline.get_control_point(self.upper_outline.get_num_points() - 2).x
        {
            self.upper_outline.del_point();
        }

        // The lower contour.
        self.lower_outline.reset(0);
        for i in 0..V::NUM_LOWER_COVER_RIBS {
            let pt = self.surface[V::LOWER_COVER].get_vertex(i, lower_cover_point).to_point2d();
            self.lower_outline.add_point(pt);
        }
        for i in 0..V::NUM_TEETH_POINTS - 1 {
            let pt = self.surface[V::LOWER_TEETH].get_vertex(teeth_rib, i).to_point2d();
            self.lower_outline.add_point(pt);
        }
        for i in 0..V::NUM_INNER_LIP_POINTS + 2 {
            let pt = self.surface[V::LOWER_LIP].get_vertex(lip_rib, i).to_point2d();
            self.lower_outline.add_point(pt);
        }

        while self.lower_outline.get_control_point(self.lower_outline.get_num_points() - 1).x
            <= self.lower_outline.get_control_point(self.lower_outline.get_num_points() - 2).x
        {
            self.lower_outline.del_point();
        }

        // The tongue.
        self.calc_tongue();

        // The epiglottis. Must be calculated AFTER the tongue.
        p = self.surface[V::LOWER_COVER].get_vertex(V::NUM_LARYNX_RIBS - 2, V::NUM_LOWER_COVER_POINTS - 1);
        q = self.surface[V::LOWER_COVER].get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1);
        let mut v = q - p;
        v.normalize();

        a = p + an.epiglottis_width_cm * v;

        // Align the first epiglottal rib with v.
        for k in 0..V::NUM_EPIGLOTTIS_POINTS {
            p = self.surface[V::EPIGLOTTIS_ORIGINAL].get_vertex(0, k);
            x = v.x * p.x - v.y * p.y;
            y = v.y * p.x + v.x * p.y;
            z = p.z;
            self.surface[V::EPIGLOTTIS].set_vertex_xyz(0, k, x + a.x, y + a.y, z + a.z);
        }

        // The 2nd, 3rd and 4th rib.
        let mut min_angle_rad = an.epiglottis_angle_deg * M_PI / 180.0;

        for i in 1..10 {
            // Check the first few tongue ribs.
            p = self.surface[V::TONGUE].get_vertex(i, V::NUM_TONGUE_POINTS / 2) - a;
            if p.y < an.epiglottis_height_cm {
                if p.y < 0.01 {
                    p.y = 0.01;
                }
                angle_rad = p.y.atan2(p.x);
                if angle_rad > min_angle_rad {
                    min_angle_rad = angle_rad;
                }
            }
        }

        min_angle_rad -= 0.5 * M_PI; // subtract 90 deg
        if min_angle_rad > 0.25 * M_PI {
            min_angle_rad = 0.25 * M_PI;
        }
        sinus = min_angle_rad.sin();
        cosinus = min_angle_rad.cos();

        for i in 1..V::NUM_EPIGLOTTIS_RIBS {
            for k in 0..V::NUM_EPIGLOTTIS_POINTS {
                p = self.surface[V::EPIGLOTTIS_ORIGINAL].get_vertex(i, k);
                x = cosinus * p.x - sinus * p.y;
                y = sinus * p.x + cosinus * p.y;
                z = p.z;
                self.surface[V::EPIGLOTTIS].set_vertex_xyz(i, k, x + a.x, y + a.y, z + a.z);
            }
        }

        // The uvula. Must be calculated AFTER the tongue.
        a = self.surface[V::UPPER_COVER]
            .get_vertex(V::NUM_LARYNX_RIBS + V::NUM_PHARYNX_RIBS + 1, V::NUM_UPPER_COVER_POINTS - 1);

        for i in 0..V::NUM_UVULA_RIBS {
            for k in 0..V::NUM_UVULA_POINTS {
                p = self.surface[V::UVULA_ORIGINAL].get_vertex(i, k);
                p += a;
                self.surface[V::UVULA].set_vertex(i, k, p);
            }
        }

        // The tongue contour.
        self.tongue_outline.reset(0);
        for i in 0..V::NUM_TONGUE_RIBS {
            let pt = self.surface[V::TONGUE].get_vertex(i, tongue_point).to_point2d();
            self.tongue_outline.add_point(pt);
        }

        // The epiglottis contour (for the center line).
        self.epiglottis_outline.reset(0);
        for i in 0..V::NUM_EPIGLOTTIS_RIBS {
            let pt = self.surface[V::EPIGLOTTIS].get_vertex(i, V::NUM_EPIGLOTTIS_POINTS - 1).to_point2d();
            self.epiglottis_outline.add_point(pt);
        }
        for i in (0..=V::NUM_EPIGLOTTIS_RIBS - 2).rev() {
            let pt = self.surface[V::EPIGLOTTIS].get_vertex(i, 0).to_point2d();
            self.epiglottis_outline.add_point(pt);
        }

        // Two-sided grids: mirrored at the midsagittal plane along the rib points (covers,
        // epiglottis, uvula) or along the ribs (teeth, lips).
        for (source, target) in [
            (V::UPPER_COVER, V::UPPER_COVER_TWOSIDE),
            (V::LOWER_COVER, V::LOWER_COVER_TWOSIDE),
        ] {
            self.mirror_rib_points(source, target);
        }

        for (source, target) in [
            (V::UPPER_TEETH, V::UPPER_TEETH_TWOSIDE),
            (V::LOWER_TEETH, V::LOWER_TEETH_TWOSIDE),
            (V::UPPER_LIP, V::UPPER_LIP_TWOSIDE),
            (V::LOWER_LIP, V::LOWER_LIP_TWOSIDE),
        ] {
            let (num_ribs, num_rib_points) = (self.surface[source].num_ribs, self.surface[source].num_rib_points);
            let target_ribs = self.surface[target].num_ribs;
            for i in 0..num_ribs {
                for k in 0..num_rib_points {
                    p = self.surface[source].get_vertex(i, k);
                    self.surface[target].set_vertex(i, k, p);
                    p.z = -p.z;
                    self.surface[target].set_vertex(target_ribs - 1 - i, k, p);
                }
            }
        }

        // The right filling surface between the upper and lower teeth.
        {
            let (num_ribs, num_rib_points) =
                (self.surface[V::LEFT_COVER].num_ribs, self.surface[V::LEFT_COVER].num_rib_points);
            for i in 0..num_ribs {
                for k in 0..num_rib_points {
                    p = self.surface[V::LEFT_COVER].get_vertex(i, k);
                    p.z = -p.z;
                    self.surface[V::RIGHT_COVER].set_vertex(i, k, p);
                }
            }
        }

        // The epiglottis and uvula.
        self.mirror_rib_points(V::EPIGLOTTIS, V::EPIGLOTTIS_TWOSIDE);
        self.mirror_rib_points(V::UVULA, V::UVULA_TWOSIDE);
    }

    /// Copies the source surface into the first rib points of the target and its mirror image
    /// (z -> -z) into the last rib points, for all ribs of the target.
    fn mirror_rib_points(&mut self, source: usize, target: usize) {
        let target_ribs = self.surface[target].num_ribs;
        let target_points = self.surface[target].num_rib_points;
        let source_points = self.surface[source].num_rib_points;

        for i in 0..target_ribs {
            for k in 0..source_points {
                let mut p = self.surface[source].get_vertex(i, k);
                self.surface[target].set_vertex(i, k, p);
                p.z = -p.z;
                self.surface[target].set_vertex(i, target_points - 1 - k, p);
            }
        }
    }

    /// Calculates the shape of the lips.
    pub fn calc_lips(&mut self) {
        type V = VocalTract;
        const EPSILON: f64 = 0.000001;
        const NLR: usize = VocalTract::NUM_LIP_RIBS as usize;
        let mut p0: Point3D;
        let mut p1: Point3D;
        let mut q0: Point3D;
        let mut q1: Point3D;
        let mut q: Point3D;
        let mut r: Point3D;
        let mut t: f64;
        let mut c = [Point3D::default(); 3];
        let mut weight = [0.0; 3];
        let mut curve = BezierCurve3D::new();
        let mut upper_path = LineStrip3D::new();
        let mut lower_path = LineStrip3D::new();
        let mut length: f64;
        let mut num_ribs: i32;
        let mut radius: f64;
        let mut max_x: f64;
        let mut inner_origin = [Point3D::default(); NLR]; // where along the teeth row the ribs begin
        let mut outer_origin = [Point3D::default(); NLR];
        let mut num_fixed_ribs: i32;
        let mut num_divisions = [0i32; NLR];
        let mut max_length: f64;
        let mut temp_inner_origin = [Point3D::default(); NLR];
        let mut temp_outer_origin = [Point3D::default(); NLR];

        let mut lip_radius = self.anatomy.lips_width_cm - 0.4;
        if lip_radius < 0.4 {
            lip_radius = 0.4;
        }

        let (onset, corner, f0, f1, _y_close) = self.get_important_lip_points();

        // The outer edge of the upper and lower lip -> upperPath and lowerPath.
        upper_path.reset(0);
        lower_path.reset(0);

        // From the lip onset to the lip separation point.
        let n = self.lip_corner_path.get_num_points();
        for i in 0..n - 1 {
            p0 = self.lip_corner_path.get_control_point(i);
            p1 = self.lip_corner_path.get_control_point(i + 1);

            if (p0.x <= onset.x) && (p1.x >= onset.x) {
                upper_path.add_point(onset, 1.0);
                lower_path.add_point(onset, 1.0);
            }

            if (p0.x > onset.x) && (p0.x < corner.x) {
                upper_path.add_point(p0, 1.0);
                lower_path.add_point(p0, 1.0);
            }

            if (p0.x <= corner.x) && (p1.x >= corner.x) {
                upper_path.add_point(corner, 1.0);
                lower_path.add_point(corner, 1.0);
            }
        }

        // The upper and lower lip from the lip corner to the front.
        for (path, f) in [(&mut upper_path, f0), (&mut lower_path, f1)] {
            c[0] = corner;
            c[1] = f;
            c[2] = Point3D::new(f.x, f.y, 0.0);

            weight[0] = 1.0;
            weight[1] = 1.5;
            weight[2] = 1.0;

            curve.set_points_weighted(3, Some(&c), Some(&weight));
            for i in 1..=7 {
                path.add_point(curve.get_point(i as f64 / 7.0), 1.0);
            }
        }

        // The ribs of the upper (lip = 0) and lower (lip = 1) lip.
        // C++: more than NUM_LIP_RIBS "fixed" ribs, or fewer than two, write outside the arrays
        // (a panic here); no parameter set of the tests comes near that.
        for lip in 0..2 {
            let (outer_edge, inner_edge, path, surface) = if lip == 0 {
                (self.upper_gums_outer_edge, self.upper_gums_inner_edge, &mut upper_path, V::UPPER_LIP)
            } else {
                (self.lower_gums_outer_edge, self.lower_gums_inner_edge, &mut lower_path, V::LOWER_LIP)
            };

            num_ribs = 0;
            for i in 1..V::NUM_JAW_RIBS as usize {
                p0 = outer_edge[i - 1];
                p1 = outer_edge[i];
                length = p1.x - p0.x;
                if length < EPSILON {
                    length = EPSILON;
                }

                q0 = inner_edge[i - 1];
                q1 = inner_edge[i];

                if (p0.x <= onset.x) && (p1.x >= onset.x) {
                    t = (onset.x - p0.x) / length;
                    outer_origin[num_ribs as usize] = p0 + t * (p1 - p0);
                    inner_origin[num_ribs as usize] = q0 + t * (q1 - q0);
                    num_ribs += 1;
                }

                if (p0.x <= corner.x) && (p1.x >= corner.x) {
                    t = (corner.x - p0.x) / length;
                    outer_origin[num_ribs as usize] = p0 + t * (p1 - p0);
                    inner_origin[num_ribs as usize] = q0 + t * (q1 - q0);
                    num_ribs += 1;
                }

                if p1.x > onset.x {
                    outer_origin[num_ribs as usize] = p1;
                    inner_origin[num_ribs as usize] = q1;
                    num_ribs += 1;
                }
            }

            // Insert the remaining ribs successively between the "fixed" ribs.
            num_fixed_ribs = num_ribs;
            for d in num_divisions.iter_mut() {
                *d = 1;
            }

            while num_ribs < V::NUM_LIP_RIBS {
                // Find the segment with the greatest length.
                let mut k: i32 = -1;
                max_length = -1000000.0;
                for i in 0..(num_fixed_ribs - 1).max(0) as usize {
                    length = (outer_origin[i + 1].z - outer_origin[i].z) / num_divisions[i] as f64;
                    if length > max_length {
                        max_length = length;
                        k = i as i32;
                    }
                }
                num_divisions[k as usize] += 1;
                num_ribs += 1;
            }

            num_ribs = 0;
            for i in 0..num_fixed_ribs as usize {
                if (i as i32) < num_fixed_ribs - 1 {
                    p0 = outer_origin[i];
                    p1 = outer_origin[i + 1];

                    q0 = inner_origin[i];
                    q1 = inner_origin[i + 1];
                    for k in 0..num_divisions[i] {
                        t = k as f64 / num_divisions[i] as f64;
                        temp_outer_origin[num_ribs as usize] = p0 + (p1 - p0) * t;
                        temp_inner_origin[num_ribs as usize] = q0 + (q1 - q0) * t;
                        num_ribs += 1;
                    }
                } else {
                    temp_outer_origin[num_ribs as usize] = outer_origin[i];
                    temp_inner_origin[num_ribs as usize] = inner_origin[i];
                    num_ribs += 1;
                }
            }

            for i in 0..num_ribs as usize {
                outer_origin[i] = temp_outer_origin[i];
                inner_origin[i] = temp_inner_origin[i];
            }

            // The points on the lip ribs.
            max_x = path.get_point(1.0).x;

            for i in 0..num_ribs {
                p0 = outer_origin[i as usize];
                t = i as f64 / (num_ribs - 1) as f64;
                p1 = path.get_point(t);

                // The inner lip points.
                c[0] = p0;
                c[2] = p1;

                t = 0.7;
                q = p1;
                q.y = p0.y;
                q = (1.0 - t) * q + t * p1;

                t = 0.0;

                r = p0;
                r.y = p1.y;
                r = (1.0 - t) * r + t * p1;

                t = (p0.x - outer_origin[0].x) / (outer_origin[NLR - 1].x - outer_origin[0].x);
                t = t * t * t;
                c[1] = (1.0 - t) * q + t * r;

                weight[0] = 1.0;
                weight[1] = 2.0;
                weight[2] = 1.0;
                curve.set_points_weighted(3, Some(&c), Some(&weight));

                self.surface[surface].set_vertex(i, 0, inner_origin[i as usize]);
                for k in 0..V::NUM_INNER_LIP_POINTS - 1 {
                    t = k as f64 / (V::NUM_INNER_LIP_POINTS - 2) as f64;
                    let pt = curve.get_point(t);
                    self.surface[surface].set_vertex(i, k + 1, pt);
                }

                // The outer lip points.
                q = p1;
                radius = lip_radius * (q.x - corner.x) / (max_x - corner.x);
                if radius < 0.0 {
                    radius = 0.0;
                }
                if lip == 0 {
                    q.y += radius;
                } else {
                    q.y -= radius;
                }

                for k in 0..V::NUM_OUTER_LIP_POINTS {
                    if lip == 0 {
                        t = -0.5 * M_PI + 0.5 * M_PI * (k + 1) as f64 / V::NUM_OUTER_LIP_POINTS as f64;
                    } else {
                        t = 0.5 * M_PI - 0.5 * M_PI * (k + 1) as f64 / V::NUM_OUTER_LIP_POINTS as f64;
                    }
                    r.x = q.x + radius * t.cos();
                    r.y = q.y + radius * t.sin();
                    r.z = q.z;

                    self.surface[surface].set_vertex(i, V::NUM_INNER_LIP_POINTS + k, r);
                }
            }
        }

        // The radiation surface.
        self.calc_radiation(corner);
    }

    /// The lip "landmarks" from which the lip surfaces are constructed:
    /// (onset, corner, F0, F1, yClose).
    pub fn get_important_lip_points(&mut self) -> (Point3D, Point3D, Point3D, Point3D, f64) {
        type V = VocalTract;
        let n = self.narrow_lip_corner_path.get_num_points();
        let an = self.anatomy;

        // Interpolation between the narrow and the wide lip corner path and transformation into
        // the global coordinate system.
        let angle_rad = 0.5 * self.param[V::JA].x * M_PI / 180.0;
        let cosinus = angle_rad.cos();
        let sinus = angle_rad.sin();
        let mut t: f64;
        let mut r = Point3D::default();

        self.lip_corner_path.reset(n);

        t = (self.param[V::LD].x - self.param[V::LD].min) / (self.param[V::LD].max - self.param[V::LD].min);
        for i in 0..n {
            let q = (1.0 - t) * self.narrow_lip_corner_path.get_control_point(i)
                + t * self.wide_lip_corner_path.get_control_point(i);

            // (dx, dy) is the vertex position relative to the fulcrum before the rotation.
            let dx = q.x + an.jaw_rest_pos.x + 0.5 * self.param[V::JX].x - an.jaw_fulcrum.x;
            let dy = q.y + 0.5 * an.jaw_rest_pos.y - an.jaw_fulcrum.y;
            r.x = cosinus * dx - sinus * dy + an.jaw_fulcrum.x;
            r.y = sinus * dx + cosinus * dy + an.jaw_fulcrum.y;
            r.z = q.z;

            self.lip_corner_path.set_point(i, r, 1.0);
        }

        // The curve parameter at which the lips separate from the teeth.
        let mut lip_corner_separation_x = self.upper_gums_outer_edge[6].x;
        if self.lower_gums_outer_edge[6].x < lip_corner_separation_x {
            lip_corner_separation_x = self.lower_gums_outer_edge[6].x;
        }

        let t0 = self
            .narrow_lip_corner_path
            .get_intersection(Point3D::new(lip_corner_separation_x, 0.0, 0.0), Point3D::new(1.0, 0.0, 0.0));

        // The curve parameter of the lip corner point.
        t = (self.param[V::LP].x - self.param[V::LP].min) / (self.param[V::LP].max - self.param[V::LP].min);

        // The lip corner point.
        let corner = self.lip_corner_path.get_point(t);

        // The onset of the lip surface.
        let onset = if t > t0 { self.lip_corner_path.get_point(t0) } else { corner };

        // The important points on the upper and lower lip.
        let t0p = self.upper_gums_outer_edge[8]; // in the midsagittal plane
        let t1p = self.lower_gums_outer_edge[8];
        let mut f0 = Point3D::default();
        let mut f1 = Point3D::default();

        const X_OFFSET: f64 = 0.1;
        let y_offset = 0.35 - t * 0.3;
        const L_MAX: f64 = 1.0;
        const L_MIN: f64 = 0.3;

        // The x-coordinate.
        t = (self.param[V::LP].x - self.param[V::LP].min) / (self.param[V::LP].max - self.param[V::LP].min);
        let l = (1.0 - t) * L_MAX + t * L_MIN;

        f0.x = corner.x + l + 0.3;
        f1.x = corner.x + l;
        if f0.x < t0p.x + X_OFFSET {
            f0.x = t0p.x + X_OFFSET;
        }
        if f1.x < t1p.x + X_OFFSET {
            f1.x = t1p.x + X_OFFSET;
        }

        // The y-coordinate.
        const MIN_T: f64 = -0.05;

        t = (self.param[V::LP].x - self.param[V::LP].min) / (self.param[V::LP].max - self.param[V::LP].min);
        let y_close = 0.5 * (t0p.y + t1p.y) + (1.0 - t) * y_offset;

        t = 0.5 * self.param[V::LD].x;
        // Full lip closure?
        if t < MIN_T {
            t = MIN_T;
        }
        f0.y = y_close + t;
        f1.y = y_close - t;

        if f0.y > t0p.y {
            f0.y = t0p.y;
        }
        if f1.y > t0p.y {
            f1.y = t0p.y;
        }
        if f0.y < t1p.y {
            f0.y = t1p.y;
        }
        if f1.y < t1p.y {
            f1.y = t1p.y;
        }

        // The z-coordinate.
        let lip_tangent = self.upper_gums_outer_edge[5] - self.upper_gums_outer_edge[0];
        f0.z = corner.z + (lip_tangent.z / lip_tangent.x) * (f0.x - corner.x);
        f1.z = corner.z + (lip_tangent.z / lip_tangent.x) * (f1.x - corner.x);

        (onset, corner, f0, f1, y_close)
    }

    /// Calculates the radiation surface.
    pub fn calc_radiation(&mut self, lip_corner: Point3D) {
        type V = VocalTract;
        const NRP: usize = VocalTract::NUM_RADIATION_POINTS as usize;
        let mut v = Point3D::default();
        let mut n = Point3D::default();
        let mut l = Point3D::default();
        let lip_point = V::NUM_INNER_LIP_POINTS;
        let mut h = 0.0;
        let mut x = [0.0; NRP];
        let mut y = [0.0; NRP];
        let mut angle_rad: f64;
        let mut min_z = 0.0;

        for i in 0..NRP {
            angle_rad = -0.5 * M_PI + M_PI * i as f64 / (V::NUM_RADIATION_POINTS - 1) as f64;
            x[i] = angle_rad.cos();
            y[i] = 0.5 * angle_rad.sin() + 0.5;
        }

        for i in 0..V::NUM_RADIATION_RIBS {
            if i < V::NUM_LIP_RIBS {
                n.set(0.0, 0.0, -1.0);

                let u = self.surface[V::UPPER_LIP].get_vertex(i, lip_point);
                l = self.surface[V::LOWER_LIP].get_vertex(i, lip_point);
                let m = 0.5 * (u + l);
                v = u - l;
                h = u.y - l.y;
                if h <= 0.0 {
                    h = 0.0;
                }

                if u.x <= lip_corner.x {
                    h = 0.0;
                } else {
                    // C++: if (newZ > minZ) { newZ = minZ; } else { minZ = newZ; }
                    let new_z = m.z - h;
                    if !(new_z > min_z) {
                        min_z = new_z;
                    }
                    h = m.z - min_z;
                }
            } else {
                angle_rad = 0.5 * M_PI
                    - 0.5 * M_PI * (i - V::NUM_LIP_RIBS + 1) as f64 / (V::NUM_RADIATION_RIBS - V::NUM_LIP_RIBS) as f64;
                n.set(angle_rad.cos(), 0.0, -angle_rad.sin());
                // Keep L, v and n from the last lip rib.
            }

            for k in 0..V::NUM_RADIATION_POINTS {
                let p = l + y[k as usize] * v + x[k as usize] * h * n;
                self.surface[V::RADIATION].set_vertex(i, k, p);
            }
        }
    }

    // ------------------------------------------------------------------------
    // The tongue.
    // ------------------------------------------------------------------------

    /// The position of the hyoid: the most anterior point of the top larynx rib of the lower
    /// cover.
    fn hyoid(&self) -> Point2D {
        type V = VocalTract;
        self.surface[V::LOWER_COVER].get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1).to_point2d()
    }

    /// The tangent on the posterior side of the tongue body circle through the hyoid:
    /// (H, T), H the position of the hyoid and T the point of contact with the tongue circle.
    pub fn get_hyoid_tongue_tangent(&self) -> (Point2D, Point2D) {
        type V = VocalTract;
        let c = Point2D::new(self.param[V::TCX].limited_x, self.param[V::TCY].limited_x);
        let rx = self.anatomy.tongue_center_radius_x_cm;
        let ry = self.anatomy.tongue_center_radius_y_cm;

        let h = self.hyoid();

        let alpha = get_ellipse_tangent(h, c, rx, ry, true);

        let t = Point2D::new(c.x + rx * alpha.cos(), c.y + ry * alpha.sin());
        (h, t)
    }

    /// Calculates the 3D shape of the tongue.
    pub fn calc_tongue(&mut self) {
        type V = VocalTract;
        const EPSILON: f64 = 0.000001;
        let mut target_curve = LineStrip2D::new();
        let mut root_curve = BezierCurve3D::new();
        let mut blade_curve = BezierCurve3D::new();
        let mut alpha = [0.0; 4];
        let mut delta: f64;
        let mut t: f64;
        let mut angle: f64;
        let an = self.anatomy;

        // With automatic tongue root calculation, TRX and TRY are calculated here.
        if an.automatic_tongue_root_calc {
            // The tongue body center position.
            let c = Point2D::new(self.param[V::TCX].limited_x, self.param[V::TCY].limited_x);
            // The position of the hyoid.
            let h = self.hyoid();
            let distance = (c - h).magnitude();

            self.param[V::TRX].x = an.tongue_root_trx_slope * distance + an.tongue_root_trx_intercept;
            self.param[V::TRY].x = an.tongue_root_try_slope * self.param[V::TCX].x + an.tongue_root_try_intercept;
        }

        // Restrict the tongue parameters so that the tongue does not extend too much beyond the
        // vocal tract covers.
        self.restrict_tongue_params();

        // C0, C1, r0 and r1 are the centers and radii of the two tongue circles.
        let mut c: Point2D;
        let c0 = Point2D::new(self.param[V::TCX].limited_x, self.param[V::TCY].limited_x);
        let c1 = Point2D::new(self.param[V::TTX].limited_x, self.param[V::TTY].limited_x);
        let r0x = an.tongue_center_radius_x_cm;
        let r0y = an.tongue_center_radius_y_cm;
        let r1 = an.tongue_tip_radius_cm;
        let mut q = [Point3D::default(); 3];
        const WEIGHT: [f64; 3] = [1.0, 2.0, 1.0];

        const NUM_TONGUE_SIDE_POINTS: usize = 5;
        let mut tongue_side_index = [0i32; NUM_TONGUE_SIDE_POINTS];
        let mut tongue_side_elevation_cm = [0.0; NUM_TONGUE_SIDE_POINTS];

        let mut left_side_height = LineStrip2D::new();
        let mut right_side_height = LineStrip2D::new();

        // The Bezier curve for the tongue root.
        q[0] = self.surface[V::LOWER_COVER].get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1);

        alpha[0] = get_ellipse_tangent(q[0].to_point2d(), c0, r0x, r0y, true);

        q[2].x = c0.x + r0x * alpha[0].cos();
        q[2].y = c0.y + r0y * alpha[0].sin();
        q[2].z = 0.0;

        q[1].x = self.param[V::TRX].x;
        q[1].y = self.param[V::TRY].x;

        alpha[0] = get_ellipse_tangent(q[1].to_point2d(), c0, r0x, r0y, true);

        q[2].x = c0.x + r0x * alpha[0].cos();
        q[2].y = c0.y + r0y * alpha[0].sin();
        q[2].z = 0.0;

        root_curve.set_points_weighted(3, Some(&q), Some(&WEIGHT));

        // The Bezier curve for the tongue blade.
        q[1].set(self.param[V::TBX].x, self.param[V::TBY].x, 0.0);

        alpha[1] = get_ellipse_tangent(q[1].to_point2d(), c0, r0x, r0y, false);

        // Make sure that alpha[1] is always smaller/equal than alpha[0]!
        if (alpha[1] > alpha[0]) && (alpha[1] - alpha[0] < 0.25 * M_PI) {
            alpha[1] = alpha[0];
        }
        q[0].x = c0.x + r0x * alpha[1].cos();
        q[0].y = c0.y + r0y * alpha[1].sin();
        q[0].z = 0.0;

        alpha[2] = get_circle_tangent(q[1].to_point2d(), c1, r1, true);
        q[2].x = c1.x + r1 * alpha[2].cos();
        q[2].y = c1.y + r1 * alpha[2].sin();
        q[2].z = 0.0;

        blade_curve.set_points_weighted(3, Some(&q), Some(&WEIGHT));

        // The entire midsagittal tongue contour from the four segments.
        target_curve.reset(0);
        tongue_side_index[0] = 0;

        // The Bezier curve for the tongue root.
        for i in 0..32 {
            target_curve.add_point(root_curve.get_point(i as f64 / 32.0).to_point2d());
        }
        tongue_side_index[1] = target_curve.get_num_points() - 8;

        // The circle segment for the tongue back.
        if alpha[0] < 0.0 {
            alpha[0] += 2.0 * M_PI;
        }
        delta = alpha[1] - alpha[0];
        if delta > -EPSILON {
            delta = -EPSILON;
        }

        for i in 0..32 {
            angle = alpha[0] + delta * i as f64 / 32.0;
            c = Point2D::new(c0.x + r0x * angle.cos(), c0.y + r0y * angle.sin());
            target_curve.add_point(c);
        }
        tongue_side_index[2] = target_curve.get_num_points() - 8;

        // The Bezier curve for the tongue blade.
        for i in 0..32 {
            target_curve.add_point(blade_curve.get_point(i as f64 / 32.0).to_point2d());
        }
        tongue_side_index[3] = target_curve.get_num_points() - 1;

        // The circle segment for the tongue tip.
        alpha[3] = 0.0;
        if alpha[2] < 0.0 {
            alpha[2] += 2.0 * M_PI;
        }
        delta = alpha[3] - alpha[2];
        if delta > -EPSILON {
            delta = -EPSILON;
        }

        for i in 0..8 {
            angle = alpha[2] + delta * i as f64 / 7.0;
            c = Point2D::new(c1.x + r1 * angle.cos(), c1.y + r1 * angle.sin());
            target_curve.add_point(c);
        }
        tongue_side_index[4] = target_curve.get_num_points() - 1;

        // The left and right tongue side splines (identical).
        tongue_side_elevation_cm[0] = 1.0;
        tongue_side_elevation_cm[1] = self.tongue_side_param_to_elevation_cm(self.param[V::TS1].x);
        tongue_side_elevation_cm[2] = self.tongue_side_param_to_elevation_cm(self.param[V::TS2].x);
        tongue_side_elevation_cm[3] = self.tongue_side_param_to_elevation_cm(self.param[V::TS3].x);
        tongue_side_elevation_cm[4] = tongue_side_elevation_cm[3];
        if tongue_side_elevation_cm[4] > 0.0 {
            tongue_side_elevation_cm[4] = 0.0;
        }

        left_side_height.reset(0);
        for i in 0..NUM_TONGUE_SIDE_POINTS {
            t = target_curve.get_curve_param(tongue_side_index[i]);
            left_side_height.add_point(Point2D::new(t, tongue_side_elevation_cm[i]));
        }

        right_side_height.reset(0);
        for i in 0..NUM_TONGUE_SIDE_POINTS {
            t = target_curve.get_curve_param(tongue_side_index[i]);
            right_side_height.add_point(Point2D::new(t, tongue_side_elevation_cm[i]));
        }

        // The points in the midsagittal plane may not exceed the contour of the vocal tract
        // hull.
        let center = Point2D::new(0.0, -1.5); // center of a circle segment
        let mut n: Point2D; // normal vector for the translation of a tongue point
        let num = target_curve.get_num_points();

        for i in 0..num {
            n = Point2D::new(0.0, 0.0);

            c = target_curve.get_control_point(i);

            if (c.x <= center.x) && (c.y <= center.y) {
                n.set(1.0, 0.0);
            } else if (c.x >= center.x) && (c.y >= center.y) {
                n.set(0.0, -1.0);
            } else if (c.x <= center.x) && (c.y >= center.y) {
                n = center - c;
            }

            if (n.x != 0.0) || (n.y != 0.0) {
                n.normalize();

                let (ok, ti, intersection) = self.upper_outline.get_special_intersection(c, n);
                if ok && (ti > 0.0) {
                    target_curve.set_point(i, intersection);
                }
            }
        }

        // The tongue ribs.
        let rib = &mut self.tongue_rib;
        let ndr = V::NUM_DYNAMIC_TONGUE_RIBS as usize;
        for i in 0..ndr {
            t = i as f64 / (ndr - 1) as f64;
            rib[i].point = target_curve.get_point(t);
            rib[i].left_side_height = left_side_height.get_function_value(t);
            rib[i].right_side_height = right_side_height.get_function_value(t);
        }

        // Low-pass filtering of the left and right tongue sides.
        const FILTER_COEFF: f64 = 0.5;

        for i in 1..ndr {
            rib[i].left_side_height += FILTER_COEFF * (rib[i - 1].left_side_height - rib[i].left_side_height);
            rib[i].right_side_height += FILTER_COEFF * (rib[i - 1].right_side_height - rib[i].right_side_height);
        }

        // The normal vectors of the tongue ribs.
        const NN: usize = 4;
        let mut n0: Point2D;
        let mut n1: Point2D;

        for i in NN..ndr - NN {
            let mut d = rib[i + 1].point - rib[i - 1].point;
            rib[i].normal = d.turn_left();
            rib[i].normal.normalize();
        }

        // Adjust the normals at the tongue root.
        n0 = Point2D::new(-1.0, 0.0);
        n1 = rib[NN].normal;
        for i in 0..NN {
            t = i as f64 / NN as f64;
            rib[i].normal = (1.0 - t) * n0 + t * n1;
        }

        // Adjust the normals at the tongue tip.
        n0 = rib[ndr - NN - 1].normal;
        n1 = Point2D::new(0.0, 1.0);
        for i in 0..NN {
            t = (i + 1) as f64 / NN as f64;
            rib[ndr - NN + i].normal = (1.0 - t) * n0 + t * n1;
        }

        // Correct any intersections between neighbouring ribs, forwards and backwards.
        let ts1_min = self.param[V::TS1].min;
        let ts1_max = self.param[V::TS1].max;
        for r in rib.iter_mut().take(ndr) {
            r.min_y = ts1_min - 0.5;
            r.max_y = ts1_max + 0.5;
        }

        let mut orig_normal = [Point2D::default(); VocalTract::NUM_TONGUE_RIBS as usize];
        let mut new_normal = [Point2D::default(); VocalTract::NUM_TONGUE_RIBS as usize];

        for i in 0..ndr {
            orig_normal[i] = self.tongue_rib[i].normal;
        }

        // The adjustment in a forward run.
        for i in 0..ndr - 1 {
            self.verify_tongue_rib_normal(i, i + 1);
        }

        for i in 0..ndr {
            new_normal[i] = self.tongue_rib[i].normal;
            self.tongue_rib[i].normal = orig_normal[i];
        }

        // The adjustment in a reverse run.
        for i in (1..ndr).rev() {
            self.verify_tongue_rib_normal(i, i - 1);
        }

        for i in 0..ndr {
            new_normal[i] += self.tongue_rib[i].normal;
            self.tongue_rib[i].normal = new_normal[i].normalize();
        }

        // The lower boundary including the mouth floor.
        let mut lower_boundary = LineStrip2D::new();

        lower_boundary.reset(0);
        c = self
            .surface[V::LOWER_COVER]
            .get_vertex(V::NUM_LARYNX_RIBS + V::NUM_THROAT_RIBS, V::NUM_LOWER_COVER_POINTS - 1)
            .to_point2d();
        c.y += 0.5;
        lower_boundary.add_point(c);

        let (ok, _, intersection) = self.lower_outline.get_closest_intersection(c, Point2D::new(1.0, 0.0));
        if ok {
            lower_boundary.add_point(intersection);
        } else {
            lower_boundary.add_point(c); // error case!
        }

        let min_y = lower_boundary.get_control_point(1).y;
        for i in V::NUM_LARYNX_RIBS + V::NUM_THROAT_RIBS..V::NUM_LOWER_COVER_RIBS {
            c = self.surface[V::LOWER_COVER].get_vertex(i, V::NUM_LOWER_COVER_POINTS - 1).to_point2d();
            if c.y > min_y {
                lower_boundary.add_point(c);
            }
        }

        for i in 0..3 {
            lower_boundary.add_point(self.surface[V::LOWER_TEETH].get_vertex(V::NUM_TEETH_RIBS - 1, i).to_point2d());
        }

        // C++: getPoint() takes a curve parameter in [0, 1]; numPoints-1 is clamped to 1.
        c = lower_boundary.get_point((lower_boundary.get_num_points() - 1) as f64);
        c.x += 10.0;
        lower_boundary.add_point(c);

        // The rib that finishes the dynamic ribs.
        let tongue_tip_radius = an.tongue_tip_radius_cm;
        let rib = &mut self.tongue_rib;

        let mut i = ndr - 1;
        if rib[i].left_side_height < rib[i].right_side_height {
            t = rib[i].left_side_height;
        } else {
            t = rib[i].right_side_height;
        }
        let mut final_point = rib[i].point + rib[i].normal * t;

        if self.param[V::TTY].limited_x - tongue_tip_radius < final_point.y {
            final_point.y = self.param[V::TTY].limited_x - tongue_tip_radius;
        }

        i = ndr;
        rib[i].normal.set(0.0, 1.0);
        rib[i].left_side_height = 0.0;
        rib[i].right_side_height = 0.0;
        rib[i].point = final_point;

        n = Point2D::new(0.0, 1.0);
        for i in (V::NUM_TONGUE_RIBS / 2) as usize..=ndr {
            // The tongue body points.
            let (ok, ti, intersection) = lower_boundary.get_closest_intersection(rib[i].point, n);
            if ok && (ti > 0.0) {
                rib[i].point = intersection;
            }

            // The tongue sides.
            let (ok, ti, _) = lower_boundary.get_closest_intersection(rib[i].point, rib[i].normal);
            if ok {
                if rib[i].left_side_height < ti {
                    rib[i].left_side_height = ti;
                }
                if rib[i].right_side_height < ti {
                    rib[i].right_side_height = ti;
                }
            }
        }

        // The most anterior three ribs.
        let ntr = V::NUM_TONGUE_RIBS as usize;

        // The third last rib at an angle of 45 degrees.
        c = rib[ntr - 4].point;
        let mut d = c;
        d.x -= 2.0 * tongue_tip_radius;
        d.y -= 2.0 * tongue_tip_radius;

        let (ok, ti, intersection) = lower_boundary.get_closest_intersection(c, d - c);
        if ok && (ti < 1.0) {
            d = intersection;
        }

        i = ntr - 3;
        rib[i].point = d;
        rib[i].normal.set(0.0, 1.0);
        rib[i].left_side_height = 0.0;
        rib[i].right_side_height = 0.0;

        // The two last tongue ribs.
        c = rib[ntr - 3].point;
        let (ok, _, intersection) = lower_boundary.get_closest_intersection(c, Point2D::new(0.0, -1.0));
        if ok {
            rib[ntr - 2].point = intersection;
        } else {
            rib[ntr - 2].point = c; // error case
        }

        if rib[ntr - 2].point.x < lower_boundary.get_control_point(1).x {
            rib[ntr - 1].point = lower_boundary.get_control_point(1);
        } else {
            rib[ntr - 1].point = rib[ntr - 2].point;
        }

        for i in [ntr - 2, ntr - 1] {
            rib[i].normal.set(0.0, 1.0);
            rib[i].left_side_height = 0.0;
            rib[i].right_side_height = 0.0;
        }

        // The actual rib shapes from their descriptions.
        self.calc_tongue_ribs();

        // The bulging at the tongue root (as for our model speaker JD).
        const NUM_BULGE_RIBS: i32 = 8;
        const BULGE_HEIGHT_CM: f64 = 0.5;
        let s = &mut self.surface[V::TONGUE];

        for i in 0..NUM_BULGE_RIBS {
            let nv = self.tongue_rib[i as usize].normal;
            for k in 0..s.num_rib_points {
                let b = BULGE_HEIGHT_CM
                    * (0.5 - 0.5 * (2.0 * M_PI * i as f64 / (NUM_BULGE_RIBS - 1) as f64).cos())
                    * (0.5 - 0.5 * (2.0 * M_PI * k as f64 / (s.num_rib_points - 1) as f64).cos());
                let mut p = s.get_vertex(i, k);
                p.x += nv.x * b;
                p.y += nv.y * b;
                s.set_vertex(i, k, p);
            }
        }
    }

    /// The elevation of the tongue side with respect to the midline for a tongue side
    /// parameter value in [-1, +1].
    pub fn tongue_side_param_to_elevation_cm(&self, param_value: f64) -> f64 {
        let mut elevation_cm;

        if param_value >= 0.0 {
            // Positive values raise the tongue sides: between 0 and 0.3, from 0 to 1 cm. Above,
            // the elevation stays constant and only the "bracing force" increases.
            const MAX_ELEVATION_CM: f64 = 1.0;
            elevation_cm = MAX_ELEVATION_CM * (param_value / 0.3);
            if elevation_cm > MAX_ELEVATION_CM {
                elevation_cm = MAX_ELEVATION_CM;
            }
        } else {
            // Negative values lower the tongue sides (only for laterals): between 0 and -0.3,
            // from 0 to -1 cm.
            const MIN_ELEVATION_CM: f64 = -1.0;
            elevation_cm = MIN_ELEVATION_CM * (param_value / -0.3);
            if elevation_cm < MIN_ELEVATION_CM {
                elevation_cm = MIN_ELEVATION_CM;
            }
        }

        elevation_cm
    }

    /// The "minimum area" for a tongue side parameter value. It ensures a minimum area in the
    /// area function to compensate for the discrete triangles of the tongue and palate.
    pub fn tongue_side_param_to_min_area_cm2(&self, param_value: f64) -> f64 {
        let mut min_area_cm2 = 0.0;

        if param_value > 0.2 {
            // Between 0.2 and 0.4, the bracing force and so the min. area increase up to
            // 0.15 cm^2 (needed for fricatives).
            const MAX_AREA_CM2: f64 = 0.15;
            min_area_cm2 = MAX_AREA_CM2 * (param_value - 0.2) / 0.2;
            if min_area_cm2 > MAX_AREA_CM2 {
                min_area_cm2 = MAX_AREA_CM2;
            }
        } else if param_value < -0.05 {
            // Between -0.05 and -0.25 (for laterals), the lateral min. area increases up to
            // 0.25 cm^2.
            const MAX_AREA_CM2: f64 = 0.25;
            min_area_cm2 = MAX_AREA_CM2 * (param_value + 0.05) / (-0.2);
            if min_area_cm2 > MAX_AREA_CM2 {
                min_area_cm2 = MAX_AREA_CM2;
            }
        }

        min_area_cm2
    }

    /// Constrains the tongue parameters so that the tongue does not stick out too much beyond
    /// the vocal tract hull.
    pub fn restrict_tongue_params(&mut self) {
        type V = VocalTract;
        const EPSILON: f64 = 0.000001;
        const DELTA: f64 = 0.3; // the tongue circles can go 3 mm beyond the hull
        let mut c: Point2D;
        let mut p0: Point2D;
        let mut upper_border = LineStrip2D::new();
        let mut lower_border_tt = LineStrip2D::new(); // lower boundary for the tongue tip circle
        let mut lower_border_tb = LineStrip2D::new(); // lower boundary for the tongue body circle
        let mut r: f64;
        let an = self.anatomy;
        let tongue_tip_radius = an.tongue_tip_radius_cm;

        // Keep the user defined values of some parameters.
        let orig_ttx = self.param[V::TTX].x;
        let orig_tty = self.param[V::TTY].x;
        let orig_tcx = self.param[V::TCX].x;
        let orig_tcy = self.param[V::TCY].x;

        // Pre-limitation of the tongue circle parameters.
        self.restrict_param(V::TCX);
        self.restrict_param(V::TCY);
        self.restrict_param(V::TTX);
        self.restrict_param(V::TTY);

        // The point A towards which the circles retract when they are outside the upper border.
        let uc = &self.surface[V::UPPER_COVER];
        let q0 =
            uc.get_vertex(V::NUM_UPPER_COVER_RIBS - V::NUM_PALATE_RIBS + 1, V::NUM_UPPER_COVER_POINTS - 1).to_point2d();
        let q1 = uc.get_vertex(V::NUM_UPPER_COVER_RIBS - 1, V::NUM_UPPER_COVER_POINTS - 1).to_point2d();
        let mut a = Point2D::new(q0.x, q1.y - (q1.x - q0.x));

        // The upper border of the tongue circles: the rear pharyngeal wall, the palatal
        // outline, the incisors, and a vertical anterior line through the incisors.
        for i in V::NUM_LARYNX_RIBS..V::NUM_UPPER_COVER_RIBS {
            upper_border.add_point(uc.get_vertex(i, V::NUM_UPPER_COVER_POINTS - 1).to_point2d());
        }
        for i in 0..2 {
            upper_border.add_point(self.surface[V::UPPER_TEETH].get_vertex(V::NUM_TEETH_RIBS - 1, i).to_point2d());
        }

        p0 = upper_border.get_control_point(upper_border.get_num_points() - 1);
        upper_border.add_point(Point2D::new(p0.x, p0.y - 10.0));

        // Extend the upper border a little radially from A.
        let n = upper_border.get_num_points();
        for i in 0..n {
            c = upper_border.get_control_point(i);
            c += normalized(c - a) * DELTA;
            if c.x > p0.x {
                c.x = p0.x;
            }
            upper_border.set_point(i, c);
        }

        // The lower border for the tongue tip.
        let lc = &self.surface[V::LOWER_COVER];
        lower_border_tt.reset(1);
        for i in V::NUM_LARYNX_RIBS - 1..V::NUM_LOWER_COVER_RIBS {
            lower_border_tt.add_point(lc.get_vertex(i, V::NUM_LOWER_COVER_POINTS - 1).to_point2d());
        }

        for i in 0..3 {
            lower_border_tt.add_point(self.surface[V::LOWER_TEETH].get_vertex(V::NUM_TEETH_RIBS - 1, i).to_point2d());
        }

        c = lower_border_tt.get_control_point(1);
        c.x -= 10.0;
        lower_border_tt.set_point(0, c);

        // The lower border for the tongue body.
        lower_border_tb.reset(1);

        p0 = lc.get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1).to_point2d();
        let p2 = lc.get_vertex(V::NUM_LOWER_COVER_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1).to_point2d();
        let mut p1 = Point2D::new(p2.x - 1.0, p0.y);

        if p1.x < p0.x {
            p1.x = p0.x;
        }

        lower_border_tb.add_point(p0);
        lower_border_tb.add_point(p1);
        lower_border_tb.add_point(p2);

        for i in 0..3 {
            lower_border_tb.add_point(self.surface[V::LOWER_TEETH].get_vertex(V::NUM_TEETH_RIBS - 1, i).to_point2d());
        }

        c = lower_border_tb.get_control_point(1);
        c.x -= 10.0;
        lower_border_tb.set_point(0, c);

        // Restrict the tongue body and the tongue tip positions.
        let rx = an.tongue_center_radius_x_cm;
        let p = &mut self.param;

        // The tongue tip must be right of the tongue body.
        if p[V::TTX].x < p[V::TCX].x + rx + tongue_tip_radius {
            p[V::TTX].x = p[V::TCX].x + rx + tongue_tip_radius;
        }

        // Limit the tongue tip position with respect to the border.
        c = Self::limit_ellipse_pos(
            Point2D::new(p[V::TTX].x, p[V::TTY].x),
            tongue_tip_radius,
            tongue_tip_radius,
            &upper_border,
            a,
        );
        p[V::TTX].x = c.x;
        p[V::TTY].x = c.y;

        // The tongue body must be left of the tongue tip.
        if p[V::TCX].x > p[V::TTX].x - rx - tongue_tip_radius {
            p[V::TCX].x = p[V::TTX].x - rx - tongue_tip_radius;
        }

        // Limit the tongue body position with respect to the border.
        c = Self::limit_ellipse_pos(
            Point2D::new(p[V::TCX].x, p[V::TCY].x),
            an.tongue_center_radius_x_cm,
            an.tongue_center_radius_y_cm,
            &upper_border,
            a,
        );
        p[V::TCX].x = c.x;
        p[V::TCY].x = c.y;

        // The tongue tip must be right of the tongue body (once again).
        if p[V::TTX].x < p[V::TCX].x + rx + tongue_tip_radius {
            p[V::TTX].x = p[V::TCX].x + rx + tongue_tip_radius;
        }

        // Limit the tongue tip with respect to the lower border, with the anchor point very
        // high, so that retractions happen essentially upwards.
        a.y = 1000.0;

        c = Self::limit_ellipse_pos(
            Point2D::new(p[V::TTX].x, p[V::TTY].x),
            tongue_tip_radius,
            tongue_tip_radius,
            &lower_border_tt,
            a,
        );
        p[V::TTX].x = c.x;
        p[V::TTY].x = c.y;

        // Limit the tongue body with respect to the lower border.
        c = Self::limit_ellipse_pos(
            Point2D::new(p[V::TCX].x, p[V::TCY].x),
            an.tongue_center_radius_x_cm,
            an.tongue_center_radius_y_cm,
            &lower_border_tb,
            a,
        );
        p[V::TCX].x = c.x;
        p[V::TCY].x = c.y;

        // Limit the middle point of the tongue root spline.
        self.restrict_param(V::TRX);
        self.restrict_param(V::TRY);
        let p = &mut self.param;

        r = an.tongue_center_radius_x_cm;
        if an.tongue_center_radius_y_cm > r {
            r = an.tongue_center_radius_y_cm;
        }

        // C is the point in the bottom-left part of the circle where the tangent has the
        // gradient -1 (see p. 30 of Birkholz' diss.).
        let mut alpha_rad = an.tongue_center_radius_y_cm.atan2(an.tongue_center_radius_x_cm);
        if (alpha_rad <= M_PI) && (alpha_rad >= -M_PI) {
            alpha_rad += M_PI;
        }
        c.x = p[V::TCX].x + alpha_rad.cos() * (an.tongue_center_radius_x_cm + EPSILON);
        c.y = p[V::TCY].x + alpha_rad.sin() * (an.tongue_center_radius_y_cm + EPSILON);

        // The hyoid (self.hyoid(), but self.param is borrowed).
        let h = self.surface[V::LOWER_COVER]
            .get_vertex(V::NUM_LARYNX_RIBS - 1, V::NUM_LOWER_COVER_POINTS - 1)
            .to_point2d();

        // Restrict the y-coordinate.
        if p[V::TRY].x < h.y {
            p[V::TRY].x = h.y;
        }
        if p[V::TRY].x > p[V::TCY].x {
            p[V::TRY].x = p[V::TCY].x;
        }

        // Restrict the x-coordinate.

        // Top-right slope.
        if p[V::TRX].x - c.x > c.y - p[V::TRY].x {
            p[V::TRX].x = c.x + c.y - p[V::TRY].x;
        }

        // Vertical left boundary.
        let min_x = p[V::TCX].x - rx - (p[V::TCY].x - h.y);
        if p[V::TRX].x < min_x {
            p[V::TRX].x = min_x;
        }

        // Vertical right boundary.
        let mut max_x = p[V::TCX].x - r;
        if h.x + 0.5 > max_x {
            max_x = h.x + 0.5;
        }
        if p[V::TRX].x > max_x {
            p[V::TRX].x = max_x;
        }

        // Limit the middle point of the tongue blade spline.
        self.restrict_param(V::TBX);
        self.restrict_param(V::TBY);
        let p = &mut self.param;

        if p[V::TBX].x < p[V::TCX].x {
            p[V::TBX].x = p[V::TCX].x;
        }
        if p[V::TBX].x > p[V::TTX].x {
            p[V::TBX].x = p[V::TTX].x;
        }

        // Later, the ellipsoid shape should be considered here!
        r = an.tongue_center_radius_x_cm;
        if an.tongue_center_radius_y_cm > r {
            r = an.tongue_center_radius_y_cm;
        }

        r += EPSILON;
        c.x = p[V::TCX].x;
        c.y = p[V::TCY].x + 1.415 * r;
        if p[V::TBY].x - c.y > p[V::TBX].x - c.x {
            p[V::TBY].x = c.y + p[V::TBX].x - c.x;
        }
        if p[V::TBY].x - c.y < -(p[V::TBX].x - c.x) {
            p[V::TBY].x = c.y - (p[V::TBX].x - c.x);
        }

        r = tongue_tip_radius + EPSILON;
        c.x = p[V::TTX].x;
        c.y = p[V::TTY].x + 1.415 * r;
        if p[V::TBY].x - c.y < p[V::TBX].x - c.x {
            p[V::TBY].x = c.y + p[V::TBX].x - c.x;
        }

        // Limit the remaining tongue parameters.
        self.restrict_param(V::TS1);
        self.restrict_param(V::TS2);
        self.restrict_param(V::TS3);

        // Most of the original parameter values were limited above: make them the limited
        // values.
        for i in [V::TCX, V::TCY, V::TTX, V::TTY, V::TBX, V::TBY, V::TRX, V::TRY, V::TS1, V::TS2, V::TS3] {
            self.param[i].limited_x = self.param[i].x;
        }

        // Only some parameters have different set and limited values.
        self.param[V::TTX].x = orig_ttx;
        self.param[V::TTY].x = orig_tty;
        self.param[V::TCX].x = orig_tcx;
        self.param[V::TCY].x = orig_tcy;
    }

    /// Moves an ellipse with the center C and the radii rx and ry on the line towards the
    /// anchor point A until it is within the given border line, and returns its center.
    pub fn limit_ellipse_pos(mut c: Point2D, rx: f64, ry: f64, border: &LineStrip2D, a: Point2D) -> Point2D {
        const EPSILON: f64 = 0.000001;
        let n = border.get_num_points();
        let mut q: Point2D;
        let rx2 = rx * rx;
        let ry2 = ry * ry;

        // The distance from the ellipse center to the anchor point A, reduced below if the
        // ellipse is outside the border.
        let mut final_t = (c - a).magnitude();
        let v = normalized(c - a);

        // Run through all points and line segments of the border line.
        for i in 0..n {
            let p0 = border.get_control_point(i);
            q = a - p0;

            // Should the ellipse move towards A until it just touches the border point P0?
            let mut denominator = v.x * v.x * ry2 + v.y * v.y * rx2;
            if denominator.abs() > EPSILON {
                let p = 2.0 * (q.x * v.x * ry2 + q.y * v.y * rx2) / denominator;
                let qq = (q.x * q.x * ry2 + q.y * q.y * rx2 - rx2 * ry2) / denominator;
                let mut root = 0.25 * p * p - qq;
                if root >= 0.0 {
                    root = root.sqrt();
                    let t = -0.5 * p - root;
                    if (t >= 0.0) && (t < final_t) {
                        final_t = t;
                    }
                }
            }

            // Should the ellipse move towards A until it just touches the border line segment
            // between P0 and P1?
            if i < n - 1 {
                let p1 = border.get_control_point(i + 1);
                let w = p1 - p0;
                let alpha_rad = (-ry * w.x).atan2(rx * w.y);
                let u = Point2D::new(rx * alpha_rad.cos(), ry * alpha_rad.sin());

                denominator = v.x * w.y - v.y * w.x;
                if denominator.abs() > EPSILON {
                    // The line segment is tangent at one side of the ellipse, or at the other.
                    for qs in [a - p0 + u, a - p0 - u] {
                        let s = (qs.y * v.x - qs.x * v.y) / denominator;
                        if (s >= 0.0) && (s <= 1.0) {
                            let t = (qs.y * w.x - qs.x * w.y) / denominator;
                            if (t >= 0.0) && (t < final_t) {
                                final_t = t;
                            }
                        }
                    }
                }
            }
        }

        c = a + v * final_t;
        c
    }

    /// Calculates the shape of the individual tongue ribs.
    pub fn calc_tongue_ribs(&mut self) {
        type V = VocalTract;
        const INVALID: f64 = VocalTract::INVALID_PROFILE_SAMPLE;
        const NTR: usize = VocalTract::NUM_TONGUE_RIBS as usize;
        const N: usize = NUM_PROFILE_SAMPLES_U;
        const N2: usize = N / 2;

        // 4.6 cm is the default width between the upper incisors.
        let width_factor = -2.0 * self.anatomy.palate_points[0].z / 4.6;
        let half_width = 1.75 * width_factor;

        // The left and right target points of all ribs.
        for r in self.tongue_rib.iter_mut().take(NTR) {
            r.left.set(-half_width, r.left_side_height);
            r.right.set(half_width, r.right_side_height);
        }

        // The very first tongue rib is the hyoid rib of the lower cover.
        let target_rib = V::NUM_LARYNX_RIBS - 1;

        for k in 0..V::NUM_TONGUE_POINTS {
            let target_point = 2 + k * (V::NUM_LOWER_COVER_POINTS * 2 - 1 - 1 - 4) / (V::NUM_TONGUE_POINTS - 1);
            let mut q;
            if target_point < V::NUM_LOWER_COVER_POINTS {
                q = self.surface[V::LOWER_COVER].get_vertex(target_rib, target_point);
            } else {
                q = self.surface[V::LOWER_COVER]
                    .get_vertex(target_rib, 2 * V::NUM_LOWER_COVER_POINTS - 1 - target_point);
                q.z = -q.z;
            }
            self.surface[V::TONGUE].set_vertex(0, k, q);
        }
        {
            let tongue = &self.surface[V::TONGUE];
            self.tongue_rib[0].min_x = tongue.get_vertex(0, 0).z;
            self.tongue_rib[0].max_x = tongue.get_vertex(0, tongue.num_rib_points - 1).z;
        }

        // Combine all ribs to a surface.
        let mut a2_left = [0.0; NTR];
        let mut a3_left = [0.0; NTR];
        let mut a2_right = [0.0; NTR];
        let mut a3_right = [0.0; NTR];
        let mut upper_profile = [[0.0; N]; NTR];
        let mut lower_profile = [[0.0; N]; NTR];
        let mut x: f64;
        let mut y: f64;
        let mut z: f64;
        let mut last_inside: bool;
        let mut is_inside: bool;
        let mut ok: bool;
        let mut min_width: f64;

        for i in 1..NTR {
            let (pt, nv) = (self.tongue_rib[i].point, self.tongue_rib[i].normal);
            self.get_cross_profiles(pt, nv, &mut upper_profile[i], &mut lower_profile[i], false);
            let up = &upper_profile[i];
            let lp = &lower_profile[i];
            let rib = &mut self.tongue_rib[i];

            // The left side (determine minX).
            let left_edge = rib.left;
            a2_left[i] = 3.0 * left_edge.y / (left_edge.x * left_edge.x);
            a3_left[i] = -2.0 * left_edge.y / (left_edge.x * left_edge.x * left_edge.x);

            rib.min_x = left_edge.x;
            last_inside = false;
            ok = false;

            for k in 0..N2 {
                x = -0.5 * V::PROFILE_LENGTH + k as f64 * V::PROFILE_SAMPLE_LENGTH;

                is_inside = false;
                if (up[k] != INVALID) && (lp[k] != INVALID) && (x >= left_edge.x) {
                    y = a2_left[i] * x * x + a3_left[i] * x * x * x;
                    if (y >= lp[k]) && (y <= up[k]) {
                        is_inside = true;
                    }
                }

                if !last_inside && is_inside {
                    rib.min_x = x;
                    ok = true;
                }

                last_inside = is_inside;
            }

            if !ok {
                rib.min_x = -0.1;
            }

            // The right side (determine maxX).
            let right_edge = rib.right;
            a2_right[i] = 3.0 * right_edge.y / (right_edge.x * right_edge.x);
            a3_right[i] = -2.0 * right_edge.y / (right_edge.x * right_edge.x * right_edge.x);

            rib.max_x = right_edge.x;
            last_inside = false;
            ok = false;

            for k in (N2 + 1..N).rev() {
                x = k as f64 * V::PROFILE_SAMPLE_LENGTH - 0.5 * V::PROFILE_LENGTH;

                is_inside = false;
                if (up[k] != INVALID) && (lp[k] != INVALID) && (x <= right_edge.x) {
                    y = a2_right[i] * x * x + a3_right[i] * x * x * x;
                    if (y >= lp[k]) && (y <= up[k]) {
                        is_inside = true;
                    }
                }

                if !last_inside && is_inside {
                    rib.max_x = x;
                    ok = true;
                }

                last_inside = is_inside;
            }

            if !ok {
                rib.max_x = 0.1;
            }

            // Every tongue rib has a minimum width, somewhat smaller at the tongue root.
            let ii = i as i32;
            if ii < 5 {
                min_width = 1.0 + 0.3 * ii as f64 / 5.0;
            } else if ii >= V::NUM_TONGUE_RIBS - 10 {
                let k = ii - (V::NUM_TONGUE_RIBS - 10);
                min_width = 1.3 - 0.5 * k as f64 / 10.0;
            } else {
                min_width = 1.3;
            }
            min_width *= width_factor; // to account for different VT depths

            if rib.max_x < min_width {
                rib.max_x = min_width;
            }
            if rib.min_x > -min_width {
                rib.min_x = -min_width;
            }
        }

        // Low-pass filter the width of the tongue forwards and backwards. The width may only
        // get smaller, never greater.
        const LOWPASS_COEFF: f64 = 0.25;
        let rib = &mut self.tongue_rib;

        for i in 1..NTR {
            z = rib[i - 1].max_x + LOWPASS_COEFF * (rib[i].max_x - rib[i - 1].max_x);
            if z <= rib[i].max_x {
                rib[i].max_x = z;
            }

            z = rib[i - 1].min_x + LOWPASS_COEFF * (rib[i].min_x - rib[i - 1].min_x);
            if z >= rib[i].min_x {
                rib[i].min_x = z;
            }
        }

        for i in (0..NTR - 1).rev() {
            z = rib[i + 1].max_x + LOWPASS_COEFF * (rib[i].max_x - rib[i + 1].max_x);
            if z <= rib[i].max_x {
                rib[i].max_x = z;
            }

            z = rib[i + 1].min_x + LOWPASS_COEFF * (rib[i].min_x - rib[i + 1].min_x);
            if z >= rib[i].min_x {
                rib[i].min_x = z;
            }
        }

        // The rib points, restricted to the hull.
        for i in 1..NTR {
            let rb = self.tongue_rib[i];
            for k in 0..V::NUM_TONGUE_POINTS {
                z = rb.min_x + (rb.max_x - rb.min_x) * k as f64 / (V::NUM_TONGUE_POINTS - 1) as f64;
                let mut t = if k <= V::NUM_TONGUE_POINTS / 2 {
                    a2_left[i] * z * z + a3_left[i] * z * z * z
                } else {
                    a2_right[i] * z * z + a3_right[i] * z * z * z
                };

                // Is the rib within the hull?
                let mut index = cpp_int((z + 0.5 * V::PROFILE_LENGTH) / V::PROFILE_SAMPLE_LENGTH);
                let mut ratio =
                    (z + 0.5 * V::PROFILE_LENGTH - index as f64 * V::PROFILE_SAMPLE_LENGTH) / V::PROFILE_SAMPLE_LENGTH;
                if index < 0 {
                    index = 0;
                    ratio = 0.0;
                }
                if index > V::NUM_PROFILE_SAMPLES - 2 {
                    index = V::NUM_PROFILE_SAMPLES - 2;
                    ratio = 1.0;
                }
                let iu = index as usize;
                let up = &upper_profile[i];

                if (up[iu] != INVALID) && (up[iu + 1] != INVALID) {
                    y = up[iu] + ratio * (up[iu + 1] - up[iu]) - 0.05;
                    if t > y {
                        t = y;
                    }
                }

                self.surface[V::TONGUE].set_vertex_xyz(
                    i as i32,
                    k,
                    rb.point.x + rb.normal.x * t,
                    rb.point.y + rb.normal.y * t,
                    z,
                );
            }
        }
    }

    /// Tests the tongue rib `rigid` for an intersection with the rib `flexible`; if they
    /// intersect, the normal of `flexible` is turned to prevent it.
    pub fn verify_tongue_rib_normal(&mut self, rigid: usize, flexible: usize) {
        let rr = self.tongue_rib[rigid];
        let fr = &mut self.tongue_rib[flexible];

        // The middle line is P + t*v with min <= t <= max.
        let r = rr.point + rr.min_y * rr.normal;
        let w = rr.point + rr.max_y * rr.normal - r;

        let p = fr.point;
        let v = fr.normal;

        let q = p - r;
        let denominator = v.x * w.y - v.y * w.x;
        if denominator != 0.0 {
            let s = (v.x * q.y - q.x * v.y) / denominator;
            if (s >= 0.0) && (s <= 1.0) {
                let t = (w.x * q.y - q.x * w.y) / denominator;
                if (t <= 0.0) && (t >= fr.min_y) {
                    fr.normal = fr.point - r;
                    fr.normal.normalize();
                } else if (t >= 0.0) && (t <= fr.max_y) {
                    fr.normal = r + w - fr.point;
                    fr.normal.normalize();
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // The acoustic center line of the vocal tract.
    // ------------------------------------------------------------------------

    /// The upper and lower limits of the cut line P + t*n, from its intersections with the
    /// outlines: (max, min, ok), ok false if one of them used a default value.
    fn center_line_limits(&self, p: Point2D, n: Point2D) -> (f64, f64, bool) {
        let (ok0, t0, _) = self.upper_outline.get_special_intersection(p, n);
        let (ok1, t1, _) = self.lower_outline.get_closest_intersection(p, n);
        let (ok2, t2, _) = self.tongue_outline.get_closest_intersection(p, n);
        let mut valid = true;

        // The upper limit.
        let max = if ok0 {
            t0
        } else {
            valid = false;
            3.0 // default value in the error case
        };

        // The lower limit.
        let min = if ok1 && ok2 {
            if t1 > t2 {
                t1
            } else {
                t2
            }
        } else if ok2 {
            t2
        } else if ok1 {
            t1
        } else {
            valid = false;
            -3.0 // default value in the error case
        };

        (max, min, valid)
    }

    /// Calculates the center line of the vocal tract.
    pub fn calc_center_line(&mut self) {
        type V = VocalTract;
        const SKIPPED_LIP_POINTS: i32 = 1;
        const NCP: usize = VocalTract::NUM_CENTERLINE_POINTS as usize;

        // The center and radii of the tongue body circle.
        let tongue_center = Point3D::new(self.param[V::TCX].limited_x, self.param[V::TCY].limited_x, 0.0);
        let tongue_radius_x = self.anatomy.tongue_center_radius_x_cm;
        let tongue_radius_y = self.anatomy.tongue_center_radius_y_cm;

        // The lengths of the three sections of the mu-line.
        let mut mu_section_length = [0.0; 3];
        let mut r: Point2D;

        let mut min_y = self.upper_outline.get_control_point(0).y;
        r = self.lower_outline.get_control_point(0);
        if r.y > min_y {
            min_y = r.y;
        }

        // The anterior termination plane is at one of the rib points of the midsagittal lip
        // rib, of the upper or lower lip, whichever is more posterior (= maxX). For non-
        // retracted lips, this is a fixed position between the lip corners and the anterior
        // tangent to the upper and lower lip, as in Lindblom 2007: "On the acoustics of spread
        // lips".
        let mut max_x =
            self.upper_outline.get_control_point(self.upper_outline.get_num_points() - 1 - SKIPPED_LIP_POINTS).x;
        r = self.lower_outline.get_control_point(self.lower_outline.get_num_points() - 1 - SKIPPED_LIP_POINTS);
        if r.x < max_x {
            max_x = r.x;
        }

        mu_section_length[0] = tongue_center.y - min_y;
        mu_section_length[1] = 0.5 * M_PI * 0.5 * (tongue_radius_x + tongue_radius_y);
        mu_section_length[2] = max_x - tongue_center.x;
        let mu_length = mu_section_length[0] + mu_section_length[1] + mu_section_length[2];

        // Intersect the hull contours with the normals of the mu-line at equal distances.

        // Two points more for the subsequent smoothing.
        let mut nu_line = [Point2D::default(); NCP + 2];
        let mut center_point: Point2D;
        let mut p = Point2D::default();
        let mut v = Point2D::default();
        let mut t_max: f64;
        let mut top: usize;
        let mut bottom: usize;

        for i in 0..NCP {
            let pos = mu_length * i as f64 / (NCP - 1) as f64;

            // The point on the mu-line and the normal vector there.
            if pos <= mu_section_length[0] {
                p.set(tongue_center.x - tongue_radius_x, tongue_center.y - mu_section_length[0] + pos);
                v.set(-1.0, 0.0);
            } else if pos <= mu_section_length[0] + mu_section_length[1] {
                let angle = M_PI - 0.5 * M_PI * (pos - mu_section_length[0]) / mu_section_length[1];
                let cosinus = angle.cos();
                let sinus = angle.sin();
                p.set(tongue_center.x + tongue_radius_x * cosinus, tongue_center.y + tongue_radius_y * sinus);
                v.set(tongue_radius_x * cosinus, tongue_radius_y * sinus);
                v.normalize();
            } else {
                p.set(
                    tongue_center.x + pos - mu_section_length[0] - mu_section_length[1],
                    tongue_center.y + tongue_radius_y,
                );
                v.set(0.0, 1.0);
            }

            // The intersections with the contour lines.
            let (ok0, t0, s0) = self.upper_outline.get_special_intersection(p, v);
            let (ok1, t1, s1) = self.lower_outline.get_closest_intersection(p, v);
            let (ok2, t2, s2) = self.tongue_outline.get_closest_intersection(p, v);
            let (ok3, t3, s3) = self.epiglottis_outline.get_first_intersection(p, v);
            let ok = [ok0, ok1, ok2, ok3];
            let t = [t0, t1, t2, t3];
            let s = [s0, s1, s2, s3];

            top = 0;
            bottom = 1;

            if ok[0] {
                // The upper contour was intersected.
                t_max = -1000000.0;
                if ok[1] && (t[1] > t_max) {
                    t_max = t[1];
                    bottom = 1;
                }
                if ok[2] && (t[2] > t_max) {
                    t_max = t[2];
                    bottom = 2;
                }
                if ok[3] && (t[3] > t_max) {
                    bottom = 3;
                }
            }

            center_point = 0.5 * (s[top] + s[bottom]);

            // The "rough center line" (for display).
            let rc = &mut self.rough_center_line[i];
            rc.point = center_point;
            rc.normal = v;
            rc.max = (t[top] - t[bottom]) / 2.0;
            rc.min = -rc.max;
            rc.pos = 0.0;

            nu_line[i + 1] = center_point;
        }

        // The nu-line is the smoothed mu-line.

        // The length of the nu-line (without the extra points at the beginning and end) and
        // the positions on it.
        let mut nu_line_length = 0.0;
        let mut nu = [0.0; NCP + 2]; // two points more

        for i in 1..NCP {
            nu[i] = nu_line_length;
            let diff = nu_line[i + 1] - nu_line[i];
            nu_line_length += diff.magnitude();
        }
        nu[NCP] = nu_line_length;

        // The beginning and end of the smoothing window.
        let mut range_point = [Point2D::default(); 2];
        let mut range_index = [0usize; 2]; // 0 <= index <= NUM_CENTERLINE_POINTS+1
        let mut range_pos = [0.0; 2];
        let mut length: f64;
        let mut d: f64;

        const RANGE_LENGTH: f64 = 2.0;
        const HALF_RANGE_LENGTH: f64 = 0.5 * RANGE_LENGTH;

        // The first and last (helping) points on the nu-line.
        nu_line[0] = nu_line[1] + Point2D::new(0.0, -HALF_RANGE_LENGTH);
        nu_line[NCP + 1] = nu_line[NCP] + Point2D::new(HALF_RANGE_LENGTH, 0.0);
        nu[0] = -HALF_RANGE_LENGTH;
        nu[NCP + 1] = nu[NCP] + HALF_RANGE_LENGTH;

        // Run through all points of the center line.
        for i in 0..NCP {
            range_pos[0] = nu_line_length * i as f64 / (NCP - 1) as f64 - HALF_RANGE_LENGTH;
            range_pos[1] = range_pos[0] + RANGE_LENGTH;

            // Move the range points forwards to their positions.
            for k in 0..2 {
                while (range_index[k] < NCP) && (range_pos[k] > nu[range_index[k] + 1]) {
                    range_index[k] += 1;
                }

                let ri = range_index[k];
                d = (range_pos[k] - nu[ri]) / (nu[ri + 1] - nu[ri]);
                range_point[k] = nu_line[ri] + d * (nu_line[ri + 1] - nu_line[ri]);
            }

            // Sum up all line segments in the current window.
            center_point = Point2D::new(0.0, 0.0);

            if range_index[1] > range_index[0] {
                // The first segment.
                length = (nu_line[range_index[0] + 1] - range_point[0]).magnitude();
                center_point += length * 0.5 * (range_point[0] + nu_line[range_index[0] + 1]);

                // The middle segments.
                for k in range_index[0] + 1..range_index[1] {
                    length = (nu_line[k + 1] - nu_line[k]).magnitude();
                    center_point += length * 0.5 * (nu_line[k] + nu_line[k + 1]);
                }

                // The last segment.
                length = (range_point[1] - nu_line[range_index[1]]).magnitude();
                center_point += length * 0.5 * (range_point[1] + nu_line[range_index[1]]);
            } else {
                // The first and last point of the window are on the same line segment.
                length = (range_point[1] - range_point[0]).magnitude();
                center_point += length * 0.5 * (range_point[0] + range_point[1]);
            }

            self.center_line[i].point = center_point / RANGE_LENGTH;
        }

        // Put the first and last point of the center line "on" the glottis and the lip plane.
        let mut q = [Point2D::default(); 2];

        // At the glottis.
        q[0] = self.upper_outline.get_control_point(0);
        q[1] = self.lower_outline.get_control_point(0);
        let cl = &mut self.center_line;
        let mut x = cl[0].point.x;
        let y = q[0].y + (q[1].y - q[0].y) * (x - q[0].x) / (q[1].x - q[0].x);

        cl[0].point.y = y;
        for c in cl.iter_mut().take(4) {
            if c.point.y < y {
                c.point.y = y;
            }
        }

        // The normal vector.
        cl[0].normal = q[0] - q[1];
        cl[0].normal.normalize();

        // At the lips.
        cl[NCP - 1].normal.set(0.0, 1.0);
        x = cl[NCP - 1].point.x;
        for c in cl.iter_mut().skip(NCP - 4) {
            if c.point.x > x {
                c.point.x = x;
            }
        }

        // The position of the center line points along the center line and its length.
        self.center_line_length = 0.0;
        for i in 0..NCP - 1 {
            cl[i].pos = self.center_line_length;
            d = (cl[i + 1].point - cl[i].point).magnitude();
            self.center_line_length += d;
        }
        cl[NCP - 1].pos = self.center_line_length;

        // The normal vectors.
        for i in 1..NCP - 1 {
            q[0] = cl[i].point - cl[i - 1].point;
            q[1] = cl[i + 1].point - cl[i].point;

            cl[i].normal.set(-q[0].y - q[1].y, q[0].x + q[1].x);
            cl[i].normal.normalize();
        }

        // The min- and max-parameters of each cut vector.
        for i in 0..NCP {
            let (pt, n) = (self.center_line[i].point, self.center_line[i].normal);
            let (max, min, valid) = self.center_line_limits(pt, n);
            let c = &mut self.center_line[i];
            c.max = max;
            c.min = min;
            // 0: the cutting line is ok; 1: it is supposed to be newly calculated later.
            c.reserved = if valid { 0.0 } else { 1.0 };
        }

        // Run through all normal vectors in a certain order and adjust their directions such
        // that they do not overlap.
        for i in 0..V::NUM_CENTERLINE_POINTS_EXPONENT {
            let num_to_check = 1 << i;
            let distance = 1 << (V::NUM_CENTERLINE_POINTS_EXPONENT - i);
            let mut index = distance / 2;

            for _ in 0..num_to_check {
                self.verify_center_line_normal(
                    (index - distance / 2) as usize,
                    index as usize,
                    (index + distance / 2) as usize,
                );
                index += distance;
            }
        }

        // Recalculate the min- and max-values of the normal vectors that have changed.
        for i in 0..NCP {
            if self.center_line[i].reserved != 0.0 {
                let (pt, n) = (self.center_line[i].point, self.center_line[i].normal);
                let (max, min, _) = self.center_line_limits(pt, n);
                self.center_line[i].max = max;
                self.center_line[i].min = min;
            }
        }
    }

    /// If the normal vector of the center line point m intersects the cut line of its left
    /// (l) or right (r) neighbour, its direction is adjusted to just prevent that.
    pub fn verify_center_line_normal(&mut self, l: usize, m: usize, r: usize) {
        let p = self.center_line[m].point;
        let v = self.center_line[m].normal;

        // The intersection with the left line, then with the right line.
        for side in [l, r] {
            let cs = self.center_line[side];
            let rr = cs.point + cs.min * cs.normal;
            let w = cs.point + cs.max * cs.normal - rr;

            let q = p - rr;
            let denominator = v.x * w.y - v.y * w.x;
            if denominator != 0.0 {
                let s = (v.x * q.y - q.x * v.y) / denominator;
                if (s >= 0.0) && (s <= 1.0) {
                    let t = (w.x * q.y - q.x * w.y) / denominator;
                    let c = &mut self.center_line[m];
                    if (t <= 0.0) && (t >= c.min) {
                        c.normal = c.point - rr;
                        c.normal.normalize();
                        c.reserved = 1.0; // because it was changed
                    } else if (t >= 0.0) && (t <= c.max) {
                        c.normal = rr + w - c.point;
                        c.normal.normalize();
                        c.reserved = 1.0; // because it was changed
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // The piecewise linear area function.
    // ------------------------------------------------------------------------

    /// Calculates the cross-sectional profile for each cut vector on the center line.
    pub fn calc_cross_sections(&mut self) {
        type V = VocalTract;
        const NCP: usize = VocalTract::NUM_CENTERLINE_POINTS as usize;
        let mut upper_profile = [0.0; NUM_PROFILE_SAMPLES_U];
        let mut lower_profile = [0.0; NUM_PROFILE_SAMPLES_U];
        let tongue_tip_radius = self.anatomy.tongue_tip_radius_cm;

        for i in 0..NCP {
            let (pt, n) = (self.center_line[i].point, self.center_line[i].normal);
            let articulator = self.get_cross_profiles(pt, n, &mut upper_profile, &mut lower_profile, true);
            V::get_cross_section(&upper_profile, &lower_profile, &mut self.cross_section[i]);

            self.cross_section[i].pos = self.center_line[i].pos;
            self.cross_section[i].articulator = articulator;
        }

        // The nasal port.
        let port_rib = V::NUM_LARYNX_RIBS + V::NUM_PHARYNX_RIBS;

        // The area.
        self.nasal_port_area_cm2 = self.anatomy.max_nasal_port_area_cm2 * self.param[V::VO].x;
        // Min. value for VO < 0: limit the port area here.
        if self.nasal_port_area_cm2 < 0.0 {
            self.nasal_port_area_cm2 = 0.0;
        }

        // The position.
        let s = &self.surface[V::UPPER_COVER];
        let port_point = s.get_vertex(port_rib, s.num_rib_points / 2).to_point2d();
        self.nasal_port_pos_cm = self.get_center_line_pos(port_point).0;

        // The position of the incisors on the center line.
        const EPSILON: f64 = 0.000001;
        let teeth_x = self.surface[V::UPPER_TEETH].get_vertex(V::NUM_TEETH_RIBS - 1, 2).x;

        // C++: without such a segment, incisorPos_cm keeps the value of the calculation before.
        for i in 0..NCP - 1 {
            let p = self.center_line[i].point;
            let q = self.center_line[i + 1].point;
            if (p.x < teeth_x) && (q.x >= teeth_x) {
                let mut t = q.x - p.x;
                if t < EPSILON {
                    t = EPSILON;
                }
                self.incisor_pos_cm = self.center_line[i].pos + ((teeth_x - p.x) / t) * (q - p).magnitude();
            }
        }

        // Cross-sections right of the anterior side of the tongue tip may not have the tongue
        // as articulator: if the tongue was cut there, it is only the mouth floor.
        for i in 0..NCP {
            let p = self.center_line[i].point;
            let w = self.center_line[i].normal;
            // Q is the center of the tongue tip circle.
            let q = Point2D::new(self.param[V::TTX].limited_x, self.param[V::TTY].limited_x);

            let r = q - p;

            // Is the cross-sectional line more than the tongue tip radius right of the tongue
            // tip center?
            if (r.y * w.x - r.x * w.y > tongue_tip_radius) && (p.x > self.param[V::TCX].limited_x) {
                if self.cross_section[i].articulator == Articulator::Tongue {
                    self.cross_section[i].articulator = Articulator::OtherArticulator;
                }
            }
        }

        // The minimal areas in some regions may not be undershot.

        // Directly around the upper incisors, the cross-sectional area is never below 15 mm^2,
        // because of the gaps between the teeth. This is required for /f,v/ and partly for "th"
        // in English.
        const LEFT_INCISOR_MARGIN_CM: f64 = 0.5; // 5 mm left of the incisor pos.
        const RIGHT_INCISOR_MARGIN_CM: f64 = 0.3; // 3 mm right of the incisor pos.
        const MIN_INCISOR_AREA_CM2: f64 = 0.15;

        for cs in self.cross_section.iter_mut() {
            if (cs.pos >= self.incisor_pos_cm - LEFT_INCISOR_MARGIN_CM)
                && (cs.pos <= self.incisor_pos_cm + RIGHT_INCISOR_MARGIN_CM)
                && (cs.area < MIN_INCISOR_AREA_CM2)
            {
                cs.area = MIN_INCISOR_AREA_CM2;
                cs.circ = 2.0 * (MIN_INCISOR_AREA_CM2 * M_PI).sqrt();
            }
        }

        // The regions of the tongue back and the tongue tip.
        let mut min_area = [0.0; 2];
        let mut min_circ = [0.0; 2];

        min_area[0] = self.tongue_side_param_to_min_area_cm2(self.param[V::TS2].x); // tongue back region
        // Lateral passages in the tongue back region are not possible.
        if self.param[V::TS2].x < 0.0 {
            min_area[0] = 0.0;
        }
        min_area[1] = self.tongue_side_param_to_min_area_cm2(self.param[V::TS3].x); // tongue tip region

        min_circ[0] = 2.0 * (min_area[0] * M_PI).sqrt();
        min_circ[1] = 2.0 * (min_area[1] * M_PI).sqrt();

        // Where along the center line do the tongue tip (circle) and the lower lip start and
        // end?
        let mut tongue_tip_right_cm = 0.0;
        let mut lower_lip_left_cm = 1000000.0;

        for cs in self.cross_section.iter() {
            let pos_cm = cs.pos;
            if cs.articulator == Articulator::Tongue {
                tongue_tip_right_cm = pos_cm;
            }

            if (cs.articulator == Articulator::LowerLip) && (pos_cm < lower_lip_left_cm) {
                lower_lip_left_cm = pos_cm;
            }
        }

        let tongue_tip_left_cm = tongue_tip_right_cm - 2.0;

        for cs in self.cross_section.iter_mut() {
            if cs.pos <= tongue_tip_left_cm {
                if cs.area < min_area[0] {
                    cs.area = min_area[0];
                }
                if cs.circ < min_circ[0] {
                    cs.circ = min_circ[0];
                }
            }

            // The "real" tongue tip often extends somewhat further to the right, so the left end
            // of the lower lips is the right boundary of the tongue tip region.
            if (cs.pos >= tongue_tip_left_cm) && (cs.pos <= lower_lip_left_cm) {
                if cs.area < min_area[1] {
                    cs.area = min_area[1];
                }
                if cs.circ < min_circ[1] {
                    cs.circ = min_circ[1];
                }
            }
        }
    }

    /// Makes sure the tile table of the surface is up to date (the fast intersection method).
    fn prepare_surface_intersections(&mut self, global_index: usize) {
        if !self.intersections_prepared[global_index] {
            // Assign all triangles to the tiles (only once!).
            self.surface[global_index].prepare_intersections();
            self.intersections_prepared[global_index] = true;
        }
    }

    /// As for_each_cut() for a caller to whom a cut made a second time changes nothing but a
    /// count (the tile list names a triangle once for every tile it lies in, and the C++ cuts it
    /// each time): f(Some((P0, P1, n))) for the first cut of a triangle, which returns whether
    /// the cut counted, and f(None) for each repeat of a cut that counted.
    fn for_each_cut_once(
        &mut self,
        global_index: usize,
        p: Point2D,
        v: Point2D,
        mut f: impl FnMut(Option<(Point2D, Point2D, Point2D)>) -> bool,
    ) {
        const MAX_LIST_ENTRIES: i32 = 1024;

        if MAKE_FASTER_INTERSECTIONS {
            let mut tiles = [0u16; Surface::MAX_LINE_TILES];
            self.prepare_surface_intersections(global_index);
            let s = &mut self.surface[global_index];

            s.prepare_intersection(p, v);
            // C++: getTriangleList() copies the triangles of these tiles into a list (and its
            // result is ignored; the tiles beyond MAX_LIST_ENTRIES are left out).
            let num_tiles = s.get_tile_list(&mut tiles, MAX_LIST_ENTRIES);

            for &tile in &tiles[..num_tiles] {
                for k in 0..s.tile_triangles(tile).len() {
                    let triangle = s.tile_triangles(tile)[k];
                    match s.cut_triangle_once(triangle) {
                        TriangleCut::None => {}
                        TriangleCut::First(p0, p1, n) => {
                            if f(Some((p0, p1, n))) {
                                s.note_triangle_cut(triangle, true);
                            }
                        }
                        TriangleCut::Repeat(counted) => {
                            if counted {
                                f(None);
                            }
                        }
                    }
                }
            }
        } else {
            self.for_each_cut(global_index, p, v, |p0, p1, n| {
                f(Some((p0, p1, n)));
            });
        }
    }

    /// Calls f(P0, P1, n) for every cut of the surface with the plane through P with the
    /// direction v, in the order of the C++ (with the tile list, or all triangles).
    fn for_each_cut(
        &mut self,
        global_index: usize,
        p: Point2D,
        v: Point2D,
        mut f: impl FnMut(Point2D, Point2D, Point2D),
    ) {
        const MAX_LIST_ENTRIES: i32 = 1024;
        let mut index_list = [0i32; MAX_LIST_ENTRIES as usize];
        let mut num_list_entries = 0;

        if MAKE_FASTER_INTERSECTIONS {
            self.prepare_surface_intersections(global_index);
            let s = &mut self.surface[global_index];

            s.prepare_intersection(p, v);
            // C++: the result is ignored; the tiles beyond MAX_LIST_ENTRIES are left out.
            s.get_triangle_list(&mut index_list, &mut num_list_entries, MAX_LIST_ENTRIES);

            for &triangle in index_list.iter().take(num_list_entries as usize) {
                if let Some((p0, p1, n)) = s.get_triangle_intersection(triangle) {
                    f(p0, p1, n);
                }
            }
        } else {
            let s = &mut self.surface[global_index];
            s.prepare_intersection(p, v);

            for i in 0..s.num_triangles {
                if let Some((p0, p1, n)) = s.get_triangle_intersection(i) {
                    f(p0, p1, n);
                }
            }
        }
    }

    /// The raw triangle cuts of the cross-section through P with the normal v. Each cut is 8
    /// numbers: [P0.x, P0.y, P1.x, P1.y, n.x, n.y, globalSurfaceIndex, localSurfaceIndex].
    /// Returns the number of cuts.
    pub fn get_raw_cuts(&mut self, p: Point2D, v: Point2D, cut_data: &mut [f64], max_cuts: i32) -> i32 {
        let mut num_cuts = 0;

        for (k, &global_index) in PROFILE_SURFACE_INDEX.iter().enumerate() {
            // C++: P1.y > MIN_PROFILE_VALUE is tested twice, P0.y not at all (also below).
            self.for_each_cut(global_index, p, v, |p0, p1, n| {
                if (num_cuts < max_cuts)
                    && (p0.y < VocalTract::MAX_PROFILE_VALUE)
                    && (p1.y < VocalTract::MAX_PROFILE_VALUE)
                    && (p1.y > VocalTract::MIN_PROFILE_VALUE)
                    && (p1.y > VocalTract::MIN_PROFILE_VALUE)
                {
                    let c = &mut cut_data[(num_cuts * 8) as usize..(num_cuts * 8 + 8) as usize];
                    c.copy_from_slice(&[p0.x, p0.y, p1.x, p1.y, n.x, n.y, global_index as f64, k as f64]);
                    num_cuts += 1;
                }
            });
        }

        // Also the cuts of the tongue (without the P0.y/P1.y bounds, as in getCrossProfiles).
        self.for_each_cut(VocalTract::TONGUE, p, v, |p0, p1, n| {
            if num_cuts < max_cuts {
                let c = &mut cut_data[(num_cuts * 8) as usize..(num_cuts * 8 + 8) as usize];
                c.copy_from_slice(&[p0.x, p0.y, p1.x, p1.y, n.x, n.y, VocalTract::TONGUE as f64, 10.0]);
                num_cuts += 1;
            }
        });

        num_cuts
    }

    /// The upper and lower profile of the cross-section through P with the normal v on the
    /// center line; returns the articulator in the midsagittal part of the lower profile.
    pub fn get_cross_profiles(
        &mut self,
        p: Point2D,
        v: Point2D,
        upper_profile: &mut [f64; NUM_PROFILE_SAMPLES_U],
        lower_profile: &mut [f64; NUM_PROFILE_SAMPLES_U],
        consider_tongue: bool,
    ) -> Articulator {
        type V = VocalTract;
        const MIN_SQUARED_NORMAL_LENGTH: f64 = 0.0000001;
        const INVALID: f64 = VocalTract::INVALID_PROFILE_SAMPLE;
        const N: usize = NUM_PROFILE_SAMPLES_U;
        const N2: usize = N / 2;
        const EXTREME: f64 = VocalTract::EXTREME_PROFILE_VALUE;

        // Which model surface made each point of the upper and lower profile?
        let mut upper_profile_surface = [-1i32; N];
        let mut lower_profile_surface = [-1i32; N];

        const MAX_CUTS: usize = 2048;

        // The cuts, each once: a cut that the C++ makes again (see for_each_cut_once()) finds the
        // profiles and the extremes of the teeth and lips below as its first time left them, or
        // lower (higher) from cuts of the same surface in between, and changes nothing. Only its
        // place in the C++ list counts, for MAX_CUTS.
        let mut cut = std::mem::take(&mut self.profile_cuts);
        cut.clear();
        let mut num_cuts_cpp = 0;

        // Initialize all profile values.
        for i in 0..N {
            upper_profile[i] = EXTREME;
            lower_profile[i] = -EXTREME;
        }

        // Cut all surfaces except the tongue and, if considerTongue == false, the uvula and
        // epiglottis: these are formed after the tongue, so they are not valid yet.
        for &global_index in PROFILE_SURFACE_INDEX.iter() {
            if consider_tongue || ((global_index != V::UVULA) && (global_index != V::EPIGLOTTIS)) {
                self.for_each_cut_once(global_index, p, v, |c| match c {
                    Some((p0, p1, n)) => {
                        let counts = (num_cuts_cpp < MAX_CUTS)
                            && (p0.y < V::MAX_PROFILE_VALUE)
                            && (p1.y < V::MAX_PROFILE_VALUE)
                            && (p1.y > V::MIN_PROFILE_VALUE)
                            && (p1.y > V::MIN_PROFILE_VALUE);
                        if counts {
                            cut.push(ProfileCut { p0, p1, n, global_surface_index: global_index });
                            num_cuts_cpp += 1;
                        }
                        counts
                    }
                    None => {
                        if num_cuts_cpp < MAX_CUTS {
                            num_cuts_cpp += 1;
                        }
                        false
                    }
                });
            }
        }

        // How were the teeth and lips cut?
        let mut upper_teeth_max_y = -EXTREME;
        let mut lower_teeth_min_y = EXTREME;
        let mut upper_lip_min_y = EXTREME;
        let mut lower_lip_max_y = -EXTREME;

        for c in cut.iter() {
            let (p0, p1) = (c.p0, c.p1);

            // The teeth (the C++ also gathers their min. y/max. y and min. x, which it does not
            // use).
            if c.global_surface_index == V::UPPER_TEETH {
                if p0.y > upper_teeth_max_y {
                    upper_teeth_max_y = p0.y;
                }
                if p1.y > upper_teeth_max_y {
                    upper_teeth_max_y = p1.y;
                }
            }
            if c.global_surface_index == V::LOWER_TEETH {
                if p0.y < lower_teeth_min_y {
                    lower_teeth_min_y = p0.y;
                }
                if p1.y < lower_teeth_min_y {
                    lower_teeth_min_y = p1.y;
                }
            }

            // The lips.
            if c.global_surface_index == V::UPPER_LIP {
                if p0.y < upper_lip_min_y {
                    upper_lip_min_y = p0.y;
                }
                if p1.y < upper_lip_min_y {
                    upper_lip_min_y = p1.y;
                }
            }
            if c.global_surface_index == V::LOWER_LIP {
                if p0.y > lower_lip_max_y {
                    lower_lip_max_y = p0.y;
                }
                if p1.y > lower_lip_max_y {
                    lower_lip_max_y = p1.y;
                }
            }
        }

        // Were both teeth (or lips) cut in the right orientation?
        let both_teeth_cut = upper_teeth_max_y > lower_teeth_min_y;
        let both_lips_cut = (upper_lip_min_y != EXTREME) && (lower_lip_max_y != -EXTREME);

        // Create the upper and lower profile.
        for c in cut.iter() {
            let (p0, p1, n) = (c.p0, c.p1, c.n);
            let gi = c.global_surface_index;

            match gi {
                // Surfaces that contribute to the upper profile.
                V::UPPER_COVER | V::UPPER_TEETH | V::UPPER_LIP | V::UVULA => {
                    if n.y < 0.0 {
                        V::insert_upper_profile_line(p0, p1, gi as i32, upper_profile, &mut upper_profile_surface);
                    }
                }
                // The lower cover is special: it may also supplement the upper profile.
                V::LOWER_COVER => {
                    if n.y > 0.0 {
                        V::insert_lower_cover_profile_line(
                            p0,
                            p1,
                            gi as i32,
                            upper_profile,
                            &mut upper_profile_surface,
                            lower_profile,
                            &mut lower_profile_surface,
                        );
                    }
                }
                // Surfaces that contribute to the lower profile.
                V::LOWER_TEETH | V::LOWER_LIP | V::EPIGLOTTIS => {
                    if n.y > 0.0 {
                        V::insert_lower_profile_line(p0, p1, gi as i32, lower_profile, &mut lower_profile_surface);
                    }
                }
                // LEFT_COVER and RADIATION can contribute to either profile, depending on the
                // surface normal, and only if the surface normal is long enough.
                _ => {
                    // Only in the oral and upper pharyngeal part of the vocal tract, because they
                    // may cause sporadic errors in the lower pharyngeal part: the normal vector v
                    // of the cutting line must not point into the bottom left (posterior)
                    // quadrant.
                    let right_orientation = !((v.x < 0.0) && (v.y < 0.0));

                    if (n.x * n.x + n.y * n.y > MIN_SQUARED_NORMAL_LENGTH) && right_orientation {
                        if n.y <= 0.0 {
                            V::insert_upper_profile_line(p0, p1, gi as i32, upper_profile, &mut upper_profile_surface);
                        } else if n.y >= 0.0 {
                            V::insert_lower_profile_line(p0, p1, gi as i32, lower_profile, &mut lower_profile_surface);
                        }
                    }
                }
            }
        }

        self.profile_cuts = cut;

        // Mark invalid profile values as such.
        for i in 0..N2 {
            if upper_profile[i] == EXTREME {
                upper_profile[i] = INVALID;
            }
            if lower_profile[i] == -EXTREME {
                lower_profile[i] = INVALID;
            }
        }

        // When the upper teeth are cut, the profile more lateral than the teeth may not be
        // higher than the lower edge of the upper teeth (analogous for the lower profile). So,
        // near the incisors, the area between the lips left and right of the teeth does not
        // count (only the profile height between the teeth). This gives a constantly smaller
        // area between the incisors, which is important for transitions from and to /sh/.
        let mut upper_limit = 1000000.0;
        let mut lower_limit = -1000000.0;

        // From median to lateral.
        for i in (0..N2).rev() {
            if upper_profile[i] != INVALID {
                if upper_profile_surface[i] == V::UPPER_TEETH as i32 && upper_profile[i] < upper_limit {
                    upper_limit = upper_profile[i];
                }

                if upper_profile[i] > upper_limit {
                    upper_profile[i] = upper_limit;
                }
            }

            if lower_profile[i] != INVALID {
                if lower_profile_surface[i] == V::LOWER_TEETH as i32 && lower_profile[i] > lower_limit {
                    lower_limit = lower_profile[i];
                }

                if lower_profile[i] < lower_limit {
                    lower_profile[i] = lower_limit;
                }
            }
        }

        // Fill gaps in the upper profile.
        let mut last_value = INVALID;

        for i in 0..N2 {
            if upper_profile[i] == INVALID {
                upper_profile[i] = last_value;
            } else {
                last_value = upper_profile[i];
            }
        }

        // All invalid samples of the lower profile are filled with minimum values from the
        // middle, until the first valid value. If all samples are invalid, assume the width of
        // the upper profile.
        let mut first_upper_valid: i32 = -1;
        let mut first_lower_valid: i32 = -1;
        for i in 0..N2 {
            if (first_lower_valid == -1) && (lower_profile[i] != INVALID) {
                first_lower_valid = i as i32;
            }
            if (first_upper_valid == -1) && (upper_profile[i] != INVALID) {
                first_upper_valid = i as i32;
            }
        }

        if first_lower_valid == -1 {
            if first_upper_valid == -1 {
                first_upper_valid = 0;
            }
            for lp in lower_profile.iter_mut().take(N2).skip(first_upper_valid as usize) {
                *lp = V::MIN_PROFILE_VALUE;
            }
        } else {
            let mut i = N2 - 1;
            while (i > 0) && (lower_profile[i] == INVALID) {
                lower_profile[i] = V::MIN_PROFILE_VALUE;
                i -= 1;
            }
        }

        // Interpolate gaps in the lower profile.
        let mut left: usize = 0;
        let mut right: usize = 0;

        for i in 0..N2 {
            if lower_profile[i] == INVALID {
                if (i <= left) || (i >= right) {
                    // Find a new valid left and right sample.
                    left = i;
                    right = i;
                    while (lower_profile[left] == INVALID) && (left > 0) {
                        left -= 1;
                    }
                    while (lower_profile[right] == INVALID) && (right < N2 - 1) {
                        right += 1;
                    }
                }

                if (i > left) && (i < right) {
                    if (lower_profile[left] != INVALID) && (lower_profile[right] != INVALID) {
                        lower_profile[i] = lower_profile[left]
                            + (i - left) as f64 * (lower_profile[right] - lower_profile[left]) / (right - left) as f64;
                    } else if lower_profile[left] != INVALID {
                        lower_profile[i] = lower_profile[left];
                    }
                }
            }
        }

        // The lower profile samples must always lie below the upper profile samples.
        for i in 0..N2 {
            if (lower_profile[i] != INVALID) && (upper_profile[i] != INVALID) && (lower_profile[i] > upper_profile[i]) {
                lower_profile[i] = upper_profile[i];
            }
        }

        // The leftmost valid sample in both profiles.
        let mut upper_left = 0;
        while (upper_profile[upper_left] == INVALID) && (upper_left < N2 - 1) {
            upper_left += 1;
        }

        let mut lower_left = 0;
        while (lower_profile[lower_left] == INVALID) && (lower_left < N2 - 1) {
            lower_left += 1;
        }

        // The leftmost valid sample index.
        let mut leftmost = N2 - 1;
        if (upper_profile[upper_left] != INVALID) && (upper_left < leftmost) {
            leftmost = upper_left;
        }
        if (lower_profile[lower_left] != INVALID) && (lower_left < leftmost) {
            leftmost = lower_left;
        }

        // Make both profiles have an equal width.
        if upper_profile[upper_left] == INVALID {
            upper_profile[upper_left] = V::MAX_PROFILE_VALUE;
        }
        if lower_profile[lower_left] == INVALID {
            lower_profile[lower_left] = V::MIN_PROFILE_VALUE;
        }

        if upper_left < lower_left {
            for i in upper_left..lower_left {
                lower_profile[i] = lower_profile[lower_left];
            }
        } else {
            for i in lower_left..upper_left {
                upper_profile[i] = upper_profile[upper_left];
            }
        }

        // When both lips were cut and are closed in the midsagittal plane, the profile is
        // closed completely!
        if both_lips_cut && !both_teeth_cut && (upper_profile[N2 - 1] == lower_profile[N2 - 1]) {
            for i in 0..N2 {
                if (upper_profile[i] != INVALID) && (lower_profile[i] != INVALID) {
                    let d = 0.5 * (lower_profile[i] + upper_profile[i]);
                    lower_profile[i] = d;
                    upper_profile[i] = d;
                }
            }
        }

        // Mirror the right half of the profiles to the left.
        for i in 0..=N2 {
            upper_profile[N - 1 - i] = upper_profile[i];
            lower_profile[N - 1 - i] = lower_profile[i];
        }
        let mut rightmost = N - 1 - leftmost;

        // Consider the tongue.
        if consider_tongue {
            let mut tongue_profile = [-EXTREME; N];
            let mut tongue_profile_surface = [-1i32; N];

            // A line put in a second time changes nothing: each cut once.
            self.for_each_cut_once(V::TONGUE, p, v, |c| {
                if let Some((p0, p1, n)) = c {
                    if n.y >= 0.0 {
                        let tongue = V::TONGUE as i32;
                        V::insert_lower_profile_line(p0, p1, tongue, &mut tongue_profile, &mut tongue_profile_surface);
                    }
                }
                false
            });

            for tp in tongue_profile.iter_mut() {
                if *tp == -EXTREME {
                    *tp = INVALID;
                }
            }

            // Linear interpolation of gaps in the tongue profile.
            left = 0;
            right = 0;

            for i in 0..N {
                if tongue_profile[i] == INVALID {
                    if (i <= left) || (i >= right) {
                        // Find a new valid left and right sample.
                        left = i;
                        right = i;
                        while (tongue_profile[left] == INVALID) && (left > 0) {
                            left -= 1;
                        }
                        while (tongue_profile[right] == INVALID) && (right < N - 1) {
                            right += 1;
                        }
                    }

                    if right > left {
                        if (tongue_profile[left] != INVALID) && (tongue_profile[right] != INVALID) {
                            tongue_profile[i] = tongue_profile[left]
                                + (i - left) as f64 * (tongue_profile[right] - tongue_profile[left])
                                    / (right - left) as f64;
                        } else if tongue_profile[left] != INVALID {
                            tongue_profile[i] = tongue_profile[left];
                        } else if tongue_profile[right] != INVALID {
                            tongue_profile[i] = tongue_profile[right];
                        }
                    }
                }
            }

            // Merge the tongue with the lower profile.
            for i in leftmost..=rightmost {
                if (tongue_profile[i] != INVALID)
                    && (lower_profile[i] != INVALID)
                    && (tongue_profile[i] > lower_profile[i])
                {
                    lower_profile[i] = tongue_profile[i];
                    lower_profile_surface[i] = tongue_profile_surface[i];
                }
            }

            while (leftmost < N2) && (lower_profile[leftmost] > upper_profile[leftmost] - 0.1) {
                leftmost += 1;
            }
            while (rightmost > N2) && (lower_profile[rightmost] > upper_profile[rightmost] - 0.1) {
                rightmost -= 1;
            }

            // The lower profile samples must always lie below the upper profile samples.
            for i in 0..N {
                if (i >= leftmost) && (i <= rightmost) {
                    if lower_profile[i] > upper_profile[i] {
                        lower_profile[i] = upper_profile[i];
                    }
                } else {
                    lower_profile[i] = INVALID;
                    upper_profile[i] = INVALID;
                }
            }
        }

        // Go from the middle to the left until the first open part (wider than a minimum
        // distance) is found in the profile. This is mostly directly in the middle (apart from
        // /l/). Then the profile is valid only as long as it stays open towards the sides. More
        // than one closure within the profile is not allowed.
        const OPEN_THRESHOLD: f64 = 0.1; // = 1 mm
        const CUTOFF_THRESHOLD: f64 = 0.01;

        let mut i: i32 = N2 as i32 - 1;
        while (upper_profile[i as usize] - lower_profile[i as usize] < OPEN_THRESHOLD) && (i > 0) {
            i -= 1;
        }
        while (upper_profile[i as usize] - lower_profile[i as usize] >= CUTOFF_THRESHOLD) && (i > 0) {
            i -= 1;
        }
        while i >= 0 {
            upper_profile[i as usize] = INVALID;
            lower_profile[i as usize] = INVALID;
            i -= 1;
        }

        let mut i = N2 - 1;
        while (upper_profile[i] - lower_profile[i] < OPEN_THRESHOLD) && (i < N - 1) {
            i += 1;
        }
        while (upper_profile[i] - lower_profile[i] >= CUTOFF_THRESHOLD) && (i < N - 1) {
            i += 1;
        }
        while i <= N - 1 {
            upper_profile[i] = INVALID;
            lower_profile[i] = INVALID;
            i += 1;
        }

        // Connect both profiles.
        leftmost = 0;
        while ((upper_profile[leftmost] == INVALID) || (lower_profile[leftmost] == INVALID)) && (leftmost < N2 - 1) {
            leftmost += 1;
        }
        if (upper_profile[leftmost] != INVALID) && (lower_profile[leftmost] != INVALID) {
            let m = 0.5 * (upper_profile[leftmost] + lower_profile[leftmost]);
            lower_profile[leftmost] = m;
            upper_profile[leftmost] = m;
        }

        rightmost = N - 1;
        while ((upper_profile[rightmost] == INVALID) || (lower_profile[rightmost] == INVALID)) && (rightmost > N2) {
            rightmost -= 1;
        }
        if (upper_profile[rightmost] != INVALID) && (lower_profile[rightmost] != INVALID) {
            let m = 0.5 * (upper_profile[rightmost] + lower_profile[rightmost]);
            lower_profile[rightmost] = m;
            upper_profile[rightmost] = m;
        }

        // The articulator of the lower profile in the midsagittal plane, from the most median
        // samples.
        let mut articulator = Articulator::OtherArticulator;

        let mut has_tongue = false;
        let mut has_lower_lip = false;
        let mut has_lower_teeth = false;

        let check_range_cm = 0.5;
        let num_check_samples = cpp_int(check_range_cm / V::PROFILE_SAMPLE_LENGTH);

        for i in 1..num_check_samples.max(1) as usize {
            let s = lower_profile_surface[N2 - i];
            if s == V::TONGUE as i32 {
                has_tongue = true;
            } else if (s == V::LOWER_LIP as i32) || (s == V::RADIATION as i32) {
                has_lower_lip = true;
            } else if s == V::LOWER_TEETH as i32 {
                has_lower_teeth = true;
            }
        }

        if has_lower_teeth {
            articulator = Articulator::LowerIncisors;
        } else if has_lower_lip {
            articulator = Articulator::LowerLip;
        } else if has_tongue {
            articulator = Articulator::Tongue;
        }

        articulator
    }

    /// The line P0-P1 moved into the middle of the profile (by half the profile length), with
    /// P0 left of P1, extended a little at both ends, and its horizontal sampling:
    /// (firstSample, lastSample, y at firstSample+1, dy per sample), or None if it has no
    /// sample (P0.x == P1.x, or both ends in the same sample).
    fn profile_line_samples(mut p0: Point2D, mut p1: Point2D) -> Option<(i32, i32, f64, f64)> {
        // If both points have the same x-value, do nothing.
        if p0.x == p1.x {
            return None;
        }

        // Move both points into the middle.
        p0.x += 0.5 * VocalTract::PROFILE_LENGTH;
        p1.x += 0.5 * VocalTract::PROFILE_LENGTH;

        // P0 must always be left of P1.
        if p0.x > p1.x {
            std::mem::swap(&mut p0, &mut p1);
        }

        // Extend the line by a little at both ends.
        const LENGTH_INC: f64 = 0.01;
        let v = normalized(p1 - p0);

        p0 -= LENGTH_INC * v;
        p1 += LENGTH_INC * v;

        // The horizontal sampling.
        let first_sample = cpp_int(p0.x / VocalTract::PROFILE_SAMPLE_LENGTH);
        let last_sample = cpp_int(p1.x / VocalTract::PROFILE_SAMPLE_LENGTH);

        if first_sample == last_sample {
            return None;
        }

        let dx = VocalTract::PROFILE_SAMPLE_LENGTH;
        let dy = (p1.y - p0.y) * dx / (p1.x - p0.x);
        let y = p0.y + ((first_sample as f64 + 1.0) * dx - p0.x) * dy / dx;
        Some((first_sample, last_sample, y, dy))
    }

    /// Samples the cutting line between P0 and P1 horizontally and inserts it into the given
    /// upper profile.
    pub fn insert_upper_profile_line(
        p0: Point2D,
        p1: Point2D,
        surface_index: i32,
        upper_profile: &mut [f64; NUM_PROFILE_SAMPLES_U],
        upper_profile_surface: &mut [i32; NUM_PROFILE_SAMPLES_U],
    ) {
        let Some((first_sample, last_sample, mut y, dy)) = Self::profile_line_samples(p0, p1) else {
            return;
        };

        for i in first_sample + 1..=last_sample {
            if (i >= 0) && (i < VocalTract::NUM_PROFILE_SAMPLES) {
                let iu = i as usize;
                if (y <= upper_profile[iu])
                    && (y >= VocalTract::MIN_PROFILE_VALUE)
                    && (y <= VocalTract::MAX_PROFILE_VALUE)
                {
                    upper_profile[iu] = y;
                    upper_profile_surface[iu] = surface_index;
                }
            }
            y += dy;
        }
    }

    /// Samples the cutting line between P0 and P1 horizontally and inserts it into the given
    /// lower profile.
    pub fn insert_lower_profile_line(
        p0: Point2D,
        p1: Point2D,
        surface_index: i32,
        lower_profile: &mut [f64; NUM_PROFILE_SAMPLES_U],
        lower_profile_surface: &mut [i32; NUM_PROFILE_SAMPLES_U],
    ) {
        let Some((first_sample, last_sample, mut y, dy)) = Self::profile_line_samples(p0, p1) else {
            return;
        };

        for i in first_sample + 1..=last_sample {
            if (i >= 0) && (i < VocalTract::NUM_PROFILE_SAMPLES) {
                let iu = i as usize;
                if (y >= lower_profile[iu])
                    && (y >= VocalTract::MIN_PROFILE_VALUE)
                    && (y <= VocalTract::MAX_PROFILE_VALUE)
                {
                    lower_profile[iu] = y;
                    lower_profile_surface[iu] = surface_index;
                }
            }
            y += dy;
        }
    }

    /// Samples the cutting line between P0 and P1 horizontally and inserts it into the given
    /// lower profile, and into the upper profile where that is not defined yet.
    pub fn insert_lower_cover_profile_line(
        p0: Point2D,
        p1: Point2D,
        surface_index: i32,
        upper_profile: &mut [f64; NUM_PROFILE_SAMPLES_U],
        upper_profile_surface: &mut [i32; NUM_PROFILE_SAMPLES_U],
        lower_profile: &mut [f64; NUM_PROFILE_SAMPLES_U],
        lower_profile_surface: &mut [i32; NUM_PROFILE_SAMPLES_U],
    ) {
        let Some((first_sample, last_sample, mut y, dy)) = Self::profile_line_samples(p0, p1) else {
            return;
        };

        for i in first_sample + 1..=last_sample {
            if (i >= 0) && (i < VocalTract::NUM_PROFILE_SAMPLES) {
                let iu = i as usize;
                if (y >= VocalTract::MIN_PROFILE_VALUE) && (y <= VocalTract::MAX_PROFILE_VALUE) {
                    if y >= lower_profile[iu] {
                        lower_profile[iu] = y;
                        lower_profile_surface[iu] = surface_index;
                    }
                    // Into the upper profile only if it was not defined yet at this place.
                    if (upper_profile[iu] == VocalTract::EXTREME_PROFILE_VALUE) && (y <= upper_profile[iu]) {
                        upper_profile[iu] = y;
                        upper_profile_surface[iu] = surface_index;
                    }
                }
            }
            y += dy;
        }
    }

    /// The area and perimeter of the cross-section with the given upper and lower profile.
    pub fn get_cross_section(
        upper_profile: &[f64; NUM_PROFILE_SAMPLES_U],
        lower_profile: &[f64; NUM_PROFILE_SAMPLES_U],
        section: &mut CrossSection,
    ) {
        const INVALID: f64 = VocalTract::INVALID_PROFILE_SAMPLE;
        const D2: f64 = VocalTract::PROFILE_SAMPLE_LENGTH * VocalTract::PROFILE_SAMPLE_LENGTH;

        section.area = 0.0;
        section.circ = 0.0;

        for i in 0..NUM_PROFILE_SAMPLES_U - 1 {
            if (upper_profile[i] != INVALID)
                && (upper_profile[i + 1] != INVALID)
                && (lower_profile[i] != INVALID)
                && (lower_profile[i + 1] != INVALID)
            {
                let mut a = upper_profile[i] - lower_profile[i];
                let mut b = upper_profile[i + 1] - lower_profile[i + 1];
                let delta_area = 0.5 * (a + b) * VocalTract::PROFILE_SAMPLE_LENGTH;
                section.area += delta_area;

                a = upper_profile[i + 1] - upper_profile[i];
                b = lower_profile[i + 1] - lower_profile[i];
                section.circ += (a * a + D2).sqrt() + (b * b + D2).sqrt();
            }
        }
    }

    // ------------------------------------------------------------------------
    // The piecewise constant area function.
    // ------------------------------------------------------------------------

    /// Calculates the piecewise constant area function (the tube sections) from the piecewise
    /// linear one (the cross-sections), using the minimum norm.
    pub fn cross_sections_to_tube_sections(&mut self) {
        type V = VocalTract;
        const EPSILON: f64 = 0.000001;
        const NTS: usize = VocalTract::NUM_TUBE_SECTIONS as usize;
        const NPS: usize = VocalTract::NUM_PHARYNX_SECTIONS as usize;
        const NCP: usize = VocalTract::NUM_CENTERLINE_POINTS as usize;
        let ts = &mut self.tube_section;
        let cs = &self.cross_section;

        // The position and length of all discrete tube sections.
        for (i, t) in ts.iter_mut().enumerate().take(NPS) {
            t.pos = self.nasal_port_pos_cm * i as f64 / V::NUM_PHARYNX_SECTIONS as f64;
        }

        const NUM_MOUTH_SECTIONS: i32 = VocalTract::NUM_TUBE_SECTIONS - VocalTract::NUM_PHARYNX_SECTIONS;
        let mouth_length = self.center_line_length - self.nasal_port_pos_cm;
        let first_section_length = mouth_length / 16.0;
        let last_section_length = mouth_length / 32.0;
        let im = NUM_MOUTH_SECTIONS as f64;
        let im2 = im * NUM_MOUTH_SECTIONS as f64;
        let im3 = im2 * NUM_MOUTH_SECTIONS as f64;
        let im4 = im3 * NUM_MOUTH_SECTIONS as f64;

        let a1 = first_section_length;
        let a2 = ((mouth_length - a1 * im) * 3.0 * im2 - im3 * (last_section_length - a1)) / im4;
        let a3 = (im2 * (last_section_length - a1) - 2.0 * im * (mouth_length - a1 * im)) / im4;

        for i in NPS..NTS {
            let k = (i - NPS) as f64;
            ts[i].pos = self.nasal_port_pos_cm + a1 * k + a2 * k * k + a3 * k * k * k;
        }

        for i in 0..NTS {
            if i < NTS - 1 {
                ts[i].length = ts[i + 1].pos - ts[i].pos;
            } else {
                ts[i].length = self.center_line_length - ts[i].pos;
            }
        }

        // Run through all discrete tube sections.
        const EXTREME: f64 = 1000000.0;
        let mut left_index: usize = 0;
        let mut right_index: usize = 0;
        let mut y: f64;
        let mut delta_y: f64;
        let mut length: f64;

        for t in ts.iter_mut() {
            let left_x = t.pos;
            let right_x = left_x + t.length;

            while (cs[left_index].pos > left_x) && (left_index > 0) {
                left_index -= 1;
            }
            while (cs[left_index + 1].pos < left_x) && (left_index < NCP - 2) {
                left_index += 1;
            }

            while (cs[right_index].pos > right_x) && (right_index > 0) {
                right_index -= 1;
            }
            while (cs[right_index + 1].pos < right_x) && (right_index < NCP - 2) {
                right_index += 1;
            }

            // The articulator of a tube section is that of the cross-section with the smallest
            // area.
            if left_index == right_index {
                // Both left and right index are left of the tube section.
                t.articulator = cs[left_index].articulator;
            } else {
                // m is the index of the first cross-section IN the tube.
                let mut m = left_index + 1;
                for k in left_index + 1..=right_index {
                    if cs[k].area < cs[m].area {
                        m = k;
                    }
                }

                t.articulator = cs[m].articulator;
            }

            // Run through all corresponding indices on the center line to determine the area
            // and perimeter of the tube section.
            t.area = EXTREME;
            t.circ = EXTREME;

            for k in left_index..=right_index {
                if (k == left_index) && (k == right_index) {
                    length = cs[left_index + 1].pos - cs[left_index].pos;
                    if length < EPSILON {
                        length = EPSILON;
                    }

                    // The cross-sectional area.
                    delta_y = cs[left_index + 1].area - cs[left_index].area;
                    y = cs[left_index].area + delta_y * (left_x - cs[left_index].pos) / length;
                    if y < t.area {
                        t.area = y;
                    }

                    y = cs[left_index].area + delta_y * (right_x - cs[left_index].pos) / length;
                    if y < t.area {
                        t.area = y;
                    }

                    // The perimeter.
                    delta_y = cs[left_index + 1].circ - cs[left_index].circ;
                    y = cs[left_index].circ + delta_y * (left_x - cs[left_index].pos) / length;
                    if y < t.circ {
                        t.circ = y;
                    }

                    y = cs[left_index].circ + delta_y * (right_x - cs[left_index].pos) / length;
                    if y < t.circ {
                        t.circ = y;
                    }
                } else if k == left_index {
                    length = cs[left_index + 1].pos - cs[left_index].pos;
                    if length < EPSILON {
                        length = EPSILON;
                    }

                    // The cross-sectional area.
                    delta_y = cs[left_index + 1].area - cs[left_index].area;
                    y = cs[left_index].area + delta_y * (left_x - cs[left_index].pos) / length;
                    if y < t.area {
                        t.area = y;
                    }

                    y = cs[left_index + 1].area;
                    if y < t.area {
                        t.area = y;
                    }

                    // The perimeter.
                    delta_y = cs[left_index + 1].circ - cs[left_index].circ;
                    y = cs[left_index].circ + delta_y * (left_x - cs[left_index].pos) / length;
                    if y < t.circ {
                        t.circ = y;
                    }

                    y = cs[left_index + 1].circ;
                    if y < t.circ {
                        t.circ = y;
                    }
                } else if k == right_index {
                    length = cs[right_index + 1].pos - cs[right_index].pos;
                    if length < EPSILON {
                        length = EPSILON;
                    }

                    // The cross-sectional area.
                    delta_y = cs[right_index + 1].area - cs[right_index].area;
                    y = cs[right_index].area;
                    if y < t.area {
                        t.area = y;
                    }

                    y = cs[right_index].area + delta_y * (right_x - cs[right_index].pos) / length;
                    if y < t.area {
                        t.area = y;
                    }

                    // The perimeter.
                    delta_y = cs[right_index + 1].circ - cs[right_index].circ;
                    y = cs[right_index].circ;
                    if y < t.circ {
                        t.circ = y;
                    }

                    y = cs[right_index].circ + delta_y * (right_x - cs[right_index].pos) / length;
                    if y < t.circ {
                        t.circ = y;
                    }
                } else {
                    // The cross-sectional area.
                    if cs[k].area < t.area {
                        t.area = cs[k].area;
                    }
                    if cs[k + 1].area < t.area {
                        t.area = cs[k + 1].area;
                    }

                    // The perimeter.
                    if cs[k].circ < t.circ {
                        t.circ = cs[k].circ;
                    }
                    if cs[k + 1].circ < t.circ {
                        t.circ = cs[k + 1].circ;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Functions mainly for calls from outside this class.
    // ------------------------------------------------------------------------

    /// The index of the vocal tract shape with the given name, or -1.
    pub fn get_shape_index(&self, name: &str) -> i32 {
        match self.shapes.iter().position(|s| s.name == name) {
            Some(k) => k as i32,
            None => -1,
        }
    }

    /// True for the name of a vocalic shape: all names that do not start with "tt-", "tb-"
    /// or "ll-".
    pub fn is_vowel_shape_name(&self, name: &str) -> bool {
        let b = name.as_bytes();
        if b.len() < 3 {
            return true;
        }
        let first_chars = &b[0..3];
        !((first_chars == b"tt-") || (first_chars == b"tb-") || (first_chars == b"ll-"))
    }

    /// The x-coordinate of the point on the rear pharynx border line at the height y.
    pub fn get_pharynx_back_x(&self, y: f64) -> f64 {
        const MIN_ANGLE_DEG: f64 = -135.0;
        const MAX_ANGLE_DEG: f64 = -45.0;

        let a = self.anatomy.pharynx_fulcrum;
        let mut angle_deg = self.anatomy.pharynx_rotation_angle_deg;

        // C++: subtracts 2*pi (radians) from an angle in degrees; the clamping below makes up
        // for it.
        if angle_deg > 0.0 {
            angle_deg -= 2.0 * M_PI;
        }
        if angle_deg < MIN_ANGLE_DEG {
            angle_deg = MIN_ANGLE_DEG;
        }
        if angle_deg > MAX_ANGLE_DEG {
            angle_deg = MAX_ANGLE_DEG;
        }
        let angle_rad = angle_deg * M_PI / 180.0;

        a.x + (y - a.y) * angle_rad.cos() / angle_rad.sin()
    }

    /// Writes the geometry of the tube sections, the teeth position and the tongue tip side
    /// elevation into the tube.
    pub fn get_tube(&self, tube: &mut Tube) {
        const N: usize = Tube::NUM_PHARYNX_MOUTH_SECTIONS;

        let mut length_cm = [0.0; N];
        let mut area_cm2 = [0.0; N];
        let mut articulator = [Articulator::OtherArticulator; N];
        let a = &self.anatomy;

        // Plint: the length scale (x * 1.0 is x, so the C++'s tube stays to the bit at 1).
        let k = self.tube_length_scale;
        tube.init_piriform_fossa(a.piriform_fossa_length_cm * k, a.piriform_fossa_volume_cm3 * k);
        tube.init_subglottal_cavity(a.subglottal_cavity_length_cm * k);
        tube.init_nasal_cavity(a.nasal_cavity_length_cm * k);

        for i in 0..N {
            let ts = &self.tube_section[i];
            length_cm[i] = ts.length * k;
            area_cm2[i] = ts.area;
            articulator[i] = ts.articulator;
        }

        let tongue_tip_side_elevation = self.param[VocalTract::TS3].x;

        tube.set_pharynx_mouth_geometry(
            &length_cm,
            &area_cm2,
            &articulator,
            self.incisor_pos_cm * k,
            tongue_tip_side_elevation,
        );
        tube.set_velum_opening(self.nasal_port_area_cm2);
    }

    /// The position on the center line nearest to the point Q: (pos, bestIndex, bestT).
    pub fn get_center_line_pos(&self, q: Point2D) -> (f64, i32, f64) {
        const EPSILON: f64 = 0.000001;
        const NCP: usize = VocalTract::NUM_CENTERLINE_POINTS as usize;
        let cl = &self.center_line;
        let mut min_dist = 1000000.0;
        let mut dist: f64;

        // Default setting.
        let mut best_index: i32 = -1;
        let mut best_t = 0.0;

        // Run through all line segments.
        for i in 0..NCP - 1 {
            let mut p0 = cl[i].point;
            let n0 = cl[i].normal;
            let mut p1 = cl[i + 1].point;
            let n1 = cl[i + 1].normal;

            // Separate P0 and P1 by a little to avoid numeric errors.
            let mut v = (p1 - p0) * EPSILON;
            p0 -= v;
            p1 += v;

            // Is Q right of P0 + t*n0 and left of P1 + t*n1?
            if ((q.x - p0.x) * n0.y - n0.x * (q.y - p0.y) >= 0.0)
                && ((q.x - p1.x) * n1.y - n1.x * (q.y - p1.y) <= 0.0)
            {
                v = p1 - p0;
                let mut r = q - p0;
                let m = n1 - n0;

                let mut denominator = v.y * m.x - v.x * m.y;
                if denominator == 0.0 {
                    denominator = EPSILON;
                }
                let p = (r.x * m.y - r.y * m.x + v.y * n0.x - v.x * n0.y) / denominator;
                let mut qq = (r.x * n0.y - r.y * n0.x) / denominator;

                qq = 0.25 * p * p - qq;
                if qq < 0.0 {
                    qq = 0.0;
                }
                qq = qq.sqrt();
                let t0 = -0.5 * p + qq;
                let t1 = -0.5 * p - qq;

                let t = if (t0 > -EPSILON) && (t0 < 1.0 + EPSILON) { t0 } else { t1 };

                // The distance between Q and the point on the center line.
                r = p0 + v * t;
                dist = (q - r).magnitude();

                if dist < min_dist {
                    min_dist = dist;
                    best_index = i as i32;
                    best_t = t;
                }
            }
        }

        // If no position was found yet, check the distance to the center line points.
        if best_index == -1 {
            best_index = 0;

            for (i, c) in cl.iter().enumerate() {
                dist = (c.point - q).magnitude();

                if dist < min_dist {
                    min_dist = dist;
                    best_index = i as i32;
                    best_t = 0.0;
                }
            }
        }

        if best_index == VocalTract::NUM_CENTERLINE_POINTS - 1 {
            best_index = VocalTract::NUM_CENTERLINE_POINTS - 2;
            best_t = 1.0;
        }

        let b = best_index as usize;
        (cl[b].pos + best_t * (cl[b + 1].pos - cl[b].pos), best_index, best_t)
    }

    /// The point and normal vector at an arbitrary position along the center line: (P, v).
    pub fn get_cut_vector(&self, mut pos: f64) -> (Point2D, Point2D) {
        const NCP: i32 = VocalTract::NUM_CENTERLINE_POINTS;
        let cl = &self.center_line;

        if pos < 0.0 {
            pos = 0.0;
        }
        if pos > self.center_line_length {
            pos = self.center_line_length;
        }

        let mut i = cpp_int(NCP as f64 * (pos / self.center_line_length)); // first estimate

        if i < 0 {
            i = 0;
        }
        if i >= NCP - 1 {
            i = NCP - 2;
        }

        while (i < NCP - 2) && (pos > cl[(i + 1) as usize].pos) {
            i += 1;
        }
        while (i > 0) && (pos < cl[i as usize].pos) {
            i -= 1;
        }
        let i = i as usize;

        let mut diff = cl[i + 1].pos - cl[i].pos;
        if diff == 0.0 {
            diff = 0.000001;
        }
        let t = (pos - cl[i].pos) / diff;

        let p = (1.0 - t) * cl[i].point + t * cl[i + 1].point;
        let mut v = (1.0 - t) * cl[i].normal + t * cl[i + 1].normal;

        v.normalize();
        (p, v)
    }

    /// Restricts the value of the given parameter to its range.
    pub fn restrict_param(&mut self, index: usize) {
        let p = &mut self.param[index];
        if p.x < p.min {
            p.x = p.min;
        }
        if p.x > p.max {
            p.x = p.max;
        }
    }

    pub fn has_unsaved_changes(&self) -> bool {
        false
    }

    pub fn clear_unsaved_changes(&mut self) {}

    /// Stores (caches) the control parameter values, so that they can be restored later.
    pub fn store_control_params(&mut self) {
        self.has_stored_control_params = true;
        for i in 0..VocalTract::NUM_PARAMS {
            self.stored_control_params[i] = self.param[i].x;
        }
    }

    /// Restores the stored control parameter values (and recalculates everything).
    pub fn restore_control_params(&mut self) {
        if !self.has_stored_control_params {
            return;
        }

        for i in 0..VocalTract::NUM_PARAMS {
            self.param[i].x = self.stored_control_params[i];
        }
        self.has_stored_control_params = false;

        self.calculate_all();
    }

    // ------------------------------------------------------------------------
    // Exports.
    // ------------------------------------------------------------------------

    /// The cross-sectional profiles of all cut vectors on the center line, as text.
    pub fn export_cross_sections(&mut self, file_name: &str) -> bool {
        const NCP: usize = VocalTract::NUM_CENTERLINE_POINTS as usize;
        let mut upper_profile = [0.0; NUM_PROFILE_SAMPLES_U];
        let mut lower_profile = [0.0; NUM_PROFILE_SAMPLES_U];
        let g = |x: f64| cpp_general(x, 6);
        let mut os = String::new();

        os.push_str("# x, y (coordinates of the point on the centerline in cm)\n");
        os.push_str("# n_x, n_y (coordinates of the normal of the point on the centerline in cm)\n");
        os.push_str("# u0, 01, ..., u95 (samples of the upper profile in cm; 1000000 means 'invalid')\n");
        os.push_str("# l0, l1, ..., l95 (samples of the lower profile in cm; 1000000 means 'invalid')\n");
        os.push_str("# There are 129 slices.\n");

        for i in 0..NCP {
            let (pt, n) = (self.center_line[i].point, self.center_line[i].normal);
            self.get_cross_profiles(pt, n, &mut upper_profile, &mut lower_profile, true);

            os.push_str(&format!("{} {}\n", g(pt.x), g(pt.y)));
            os.push_str(&format!("{} {}\n", g(n.x), g(n.y)));

            for u in upper_profile.iter() {
                os.push_str(&format!("{} ", g(*u)));
            }
            os.push('\n');

            for l in lower_profile.iter() {
                os.push_str(&format!("{} ", g(*l)));
            }
            os.push('\n');
        }

        std::fs::write(file_name, os).is_ok()
    }

    /// The vocal tract contour lines as SVG file.
    pub fn export_tract_contour_svg(&self, file_name: &str, add_center_line: bool, add_cut_vectors: bool) -> bool {
        type V = VocalTract;
        const SCALE: f64 = 37.8; // 1 cm in Corel Draw are 37.8 "default units" (pixels?)
        let mut indent = 0;
        let standard_attributes = "stroke=\"black\" stroke-width=\"1.5\" stroke-linecap=\"round\" \
                                   stroke-linejoin=\"round\" fill=\"none\"";
        let stippled_attribute = "stroke-dasharray=\"4.158, 4.158\"";
        let include_teeth = true;
        let include_ribs = false;
        let pad = |n: i32| " ".repeat(n.max(0) as usize);
        let g = |x: f64| cpp_general(x, 6);
        let mut os = String::new();

        if std::fs::File::create(file_name).is_err() {
            println!("Error: Could not open the SVG file");
            return false;
        }

        // The header; open the svg and the group element.
        os.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
        os.push_str(
            "<svg width=\"100%\" height=\"100%\" viewBox=\"-160 -90 480 420\" version=\"1.1\" \
             xmlns=\"http://www.w3.org/2000/svg\">\n",
        );
        indent += 2;

        os.push_str(&format!(
            "{}<rect x=\"-160\" y=\"-90\" width=\"100%\" height=\"100%\" fill=\"white\" />\n",
            pad(indent)
        ));

        os.push_str(&format!("{}<g>\n", pad(indent)));
        indent += 2;

        let open = |os: &mut String, indent: i32| {
            os.push_str(&format!("{}<polyline {} points=\"", pad(indent), standard_attributes));
        };
        let close = |os: &mut String| os.push_str("\"/>\n");
        let sf = &self.surface;

        // The upper contour.

        // The first part of the upper cover.
        open(&mut os, indent);
        let s = &sf[V::UPPER_COVER];
        V::add_ribs_svg(&mut os, s, 0, V::NUM_LARYNX_RIBS + V::NUM_PHARYNX_RIBS, s.num_rib_points - 1);
        close(&mut os);

        // The uvula.
        open(&mut os, indent);
        let s = &sf[V::UVULA];
        V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 1, s.num_rib_points - 1);
        V::add_ribs_svg(&mut os, s, s.num_ribs - 1, 0, 0);
        close(&mut os);

        // The last part of the upper cover.
        open(&mut os, indent);
        let s = &sf[V::UPPER_COVER];
        V::add_ribs_svg(&mut os, s, V::NUM_LARYNX_RIBS + V::NUM_PHARYNX_RIBS + 1, s.num_ribs - 1, s.num_rib_points - 1);

        // The upper incisors.
        let s = &sf[V::UPPER_TEETH];
        V::add_rib_points_svg(&mut os, s, s.num_ribs - 2, 0, 3);

        // The upper lip.
        let s = &sf[V::UPPER_LIP];
        V::add_rib_points_svg(&mut os, s, s.num_ribs - 1, 1, s.num_rib_points - 1);
        close(&mut os);

        // The lower cover.

        // The laryngeal part of the lower cover.
        open(&mut os, indent);
        let s = &sf[V::LOWER_COVER];
        V::add_ribs_svg(&mut os, s, 0, V::NUM_LARYNX_RIBS - 1, s.num_rib_points - 1);
        close(&mut os);

        // The epiglottis.
        open(&mut os, indent);
        let s = &sf[V::EPIGLOTTIS];
        V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 1, s.num_rib_points - 1);
        V::add_ribs_svg(&mut os, s, s.num_ribs - 1, 0, 0);
        close(&mut os);

        // The rest of the lower cover.
        open(&mut os, indent);
        let s = &sf[V::LOWER_COVER];
        V::add_ribs_svg(&mut os, s, V::NUM_LARYNX_RIBS, s.num_ribs - 1, s.num_rib_points - 1);

        // The lower incisors.
        let s = &sf[V::LOWER_TEETH];
        V::add_rib_points_svg(&mut os, s, s.num_ribs - 2, 0, 3);

        // The lower lip.
        let s = &sf[V::LOWER_LIP];
        V::add_rib_points_svg(&mut os, s, s.num_ribs - 1, 1, s.num_rib_points - 1);
        close(&mut os);

        // The ribs of the upper and lower cover.
        if include_ribs {
            for cover in [V::UPPER_COVER, V::LOWER_COVER] {
                let s = &sf[cover];
                for i in 0..s.num_ribs {
                    open(&mut os, indent);
                    V::add_rib_points_svg(&mut os, s, i, 0, s.num_rib_points - 1);
                    close(&mut os);
                }
            }

            // The border between the upper and lower cover.
            let s = &sf[V::UPPER_COVER];
            open(&mut os, indent);
            V::add_ribs_svg(&mut os, s, 0, V::NUM_LARYNX_RIBS + V::NUM_PHARYNX_RIBS + V::NUM_VELUM_RIBS - 1, 0);
            close(&mut os);
        }

        // The tongue.
        let s = &sf[V::TONGUE];
        open(&mut os, indent);
        V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 1, s.num_rib_points / 2);
        close(&mut os);

        // Off the center line (1 cm to the right).
        os.push_str(&format!("{}<polyline {} {}", pad(indent), standard_attributes, stippled_attribute));
        os.push_str(" points=\"");
        V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 1, 1);
        close(&mut os);

        // The teeth.
        if include_teeth {
            // The upper teeth.
            let s = &sf[V::UPPER_TEETH];
            open(&mut os, indent);
            V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 1, 0); // upper inner edge
            close(&mut os);

            open(&mut os, indent);
            V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 5, 2); // lower outer edge
            close(&mut os);

            open(&mut os, indent);
            V::add_rib_points_svg(&mut os, s, 0, 0, 1); // the most posterior rib completely
            close(&mut os);

            // The lower teeth.
            let s = &sf[V::LOWER_TEETH];
            open(&mut os, indent);
            V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 1, 0); // lower inner edge
            close(&mut os);

            open(&mut os, indent);
            V::add_ribs_svg(&mut os, s, 0, s.num_ribs - 8, 2); // upper outer edge
            close(&mut os);

            open(&mut os, indent);
            V::add_rib_points_svg(&mut os, s, 0, 0, 1); // the most posterior rib completely
            close(&mut os);
        }

        let cl = &self.center_line;
        let line = |os: &mut String, indent: i32, p0: Point2D, p1: Point2D, width: &str| {
            os.push_str(&format!(
                "{}<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"rgb(0,0,0)\" stroke-width=\"{}\" \
                 stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n",
                pad(indent),
                g(SCALE * p0.x),
                g(-SCALE * p0.y),
                g(SCALE * p1.x),
                g(-SCALE * p1.y),
                width
            ));
        };

        // The center line.
        if add_center_line {
            os.push_str(&format!("{}<g>\n", pad(indent)));
            indent += 2;

            for i in 0..(V::NUM_CENTERLINE_POINTS - 1) as usize {
                line(&mut os, indent, cl[i].point, cl[i + 1].point, "2.0");
            }

            indent -= 2;
            os.push_str(&format!("{}</g>\n", pad(indent)));
        }

        // The normal vectors.
        if add_cut_vectors {
            os.push_str(&format!("{}<g>\n", pad(indent)));
            indent += 2;

            for c in cl.iter() {
                let p0 = c.point + c.min * c.normal;
                let p1 = c.point + c.max * c.normal;
                line(&mut os, indent, p0, p1, "1.0");
            }

            indent -= 2;
            os.push_str(&format!("{}</g>\n", pad(indent)));
        }

        // Close the group element.
        indent -= 2;
        os.push_str(&format!("{}</g>\n", pad(indent)));

        // Close the svg element.
        os.push_str("</svg>\n");

        std::fs::write(file_name, os).is_ok()
    }

    /// Adds the coordinates of some rib points (from firstRibPoint to lastRibPoint, either way)
    /// to the SVG text.
    pub fn add_rib_points_svg(os: &mut String, s: &Surface, rib: i32, first_rib_point: i32, last_rib_point: i32) {
        if (rib < 0)
            || (rib >= s.num_ribs)
            || (first_rib_point < 0)
            || (first_rib_point >= s.num_rib_points)
            || (last_rib_point < 0)
            || (last_rib_point >= s.num_rib_points)
        {
            return;
        }

        const SCALE: f64 = 37.8;
        let mut add = |i: i32| {
            let p = s.get_vertex(rib, i);
            os.push_str(&format!("{} {} ", cpp_fixed(p.x * SCALE, 4), cpp_fixed(-p.y * SCALE, 4)));
        };

        if last_rib_point >= first_rib_point {
            (first_rib_point..=last_rib_point).for_each(&mut add);
        } else {
            (last_rib_point..=first_rib_point).rev().for_each(&mut add);
        }
    }

    /// Adds the coordinates of a rib point of some ribs (from firstRib to lastRib, either way)
    /// to the SVG text.
    pub fn add_ribs_svg(os: &mut String, s: &Surface, first_rib: i32, last_rib: i32, rib_point: i32) {
        if (rib_point < 0)
            || (rib_point >= s.num_rib_points)
            || (first_rib < 0)
            || (first_rib >= s.num_ribs)
            || (last_rib < 0)
            || (last_rib >= s.num_ribs)
        {
            return;
        }

        const SCALE: f64 = 37.8;
        let mut add = |i: i32| {
            let p = s.get_vertex(i, rib_point);
            os.push_str(&format!("{} {} ", cpp_fixed(p.x * SCALE, 4), cpp_fixed(-p.y * SCALE, 4)));
        };

        if last_rib >= first_rib {
            (first_rib..=last_rib).for_each(&mut add);
        } else {
            (last_rib..=first_rib).rev().for_each(&mut add);
        }
    }
}

// ----------------------------------------------------------------------------
// Helpers.
// ----------------------------------------------------------------------------

/// The surfaces cut for the profiles: first those of the upper profile, then those of the lower
/// profile, then those that may contribute to both.
const PROFILE_SURFACE_INDEX: [usize; 10] = [
    VocalTract::UPPER_COVER,
    VocalTract::UPPER_TEETH,
    VocalTract::UPPER_LIP,
    VocalTract::UVULA,
    VocalTract::LOWER_COVER,
    VocalTract::LOWER_TEETH,
    VocalTract::LOWER_LIP,
    VocalTract::EPIGLOTTIS,
    VocalTract::LEFT_COVER,
    VocalTract::RADIATION,
];

/// A string as printf's %s prints it: up to the first NUL.
fn c_str(s: &str) -> &str {
    s.split('\0').next().unwrap_or("")
}

/// printf("%.<prec>f", x) (glibc: "nan", "-nan", "inf", "-inf").
fn cpp_fixed(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    format!("{:.*}", prec, x)
}

/// `os << x` with the stream precision p: printf("%.<p>g", x).
fn cpp_general(x: f64, p: i32) -> String {
    let p = if p == 0 { 1 } else { p };
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let e = format!("{:.*e}", (p - 1) as usize, x);
    let (mantissa, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= p {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mantissa), sign, exp.abs())
    } else {
        strip(&format!("{:.*}", (p - 1 - exp) as usize, x))
    }
}

/// The part of std::istringstream that readAnatomyXml uses: `is >> x` for doubles (libstdc++:
/// skip white space, gather the characters of a number, convert them with strtod), with the
/// eof and fail flags.
struct NumberStream<'a> {
    s: &'a [u8],
    pos: usize,
    eof: bool,
    fail: bool,
}

impl<'a> NumberStream<'a> {
    fn new(s: &'a str) -> Self {
        NumberStream { s: s.as_bytes(), pos: 0, eof: false, fail: false }
    }

    /// is >> x. x is left unchanged when the stream is not good or only white space is left,
    /// and set to 0 when the characters do not form a number.
    // C++: a number out of range sets x to +-DBL_MAX and the failbit; here it is +-inf.
    fn read(&mut self, x: &mut f64) {
        if self.eof || self.fail {
            self.fail = true;
            return;
        }
        let s = self.s;
        let is_space = |c: u8| c == b' ' || (0x09..=0x0d).contains(&c);
        while self.pos < s.len() && is_space(s[self.pos]) {
            self.pos += 1;
        }
        if self.pos == s.len() {
            self.eof = true;
            self.fail = true;
            return;
        }

        let start = self.pos;
        if s[self.pos] == b'+' || s[self.pos] == b'-' {
            self.pos += 1;
        }
        let mut found_mantissa = false;
        let mut found_dec = false;
        let mut found_exp = false;
        loop {
            if self.pos == s.len() {
                self.eof = true;
                break;
            }
            let c = s[self.pos];
            if c.is_ascii_digit() {
                found_mantissa = true;
                self.pos += 1;
            } else if c == b'.' && !found_dec && !found_exp {
                found_dec = true;
                self.pos += 1;
            } else if (c == b'e' || c == b'E') && !found_exp && found_mantissa {
                found_exp = true;
                self.pos += 1;
                if self.pos < s.len() && (s[self.pos] == b'+' || s[self.pos] == b'-') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }

        match std::str::from_utf8(&s[start..self.pos]).ok().and_then(|t| t.parse::<f64>().ok()) {
            Some(v) => *x = v,
            None => {
                *x = 0.0;
                self.fail = true;
            }
        }
    }
}

/// The default anatomy that init() reads (a string in VocalTract::init()).
const DEFAULT_ANATOMY_XML: &str = concat!(
    "<anatomy>\n",
    "  <!--****************************************************************************-->\n",
    "  <palate>\n",
    "    <p0 x=\"0.2\" z=\"-2.3\" teeth_height=\"0.5\" top_teeth_width=\"1.05\" bottom_teeth_width=\"1.05\" palate_height=\"1.3\" palate_angle_deg=\"39.5\"/>\n",
    "    <p1 x=\"0.9\" z=\"-2.2\" teeth_height=\"0.5\" top_teeth_width=\"1.05\" bottom_teeth_width=\"1.05\" palate_height=\"1.15\" palate_angle_deg=\"39.5\"/>\n",
    "    <p2 x=\"1.8\" z=\"-2.0\" teeth_height=\"0.5\" top_teeth_width=\"1.0\" bottom_teeth_width=\"1.0\" palate_height=\"1.425\" palate_angle_deg=\"60.8\"/>\n",
    "    <p3 x=\"2.8\" z=\"-1.8\" teeth_height=\"0.5\" top_teeth_width=\"1.0\" bottom_teeth_width=\"1.0\" palate_height=\"1.6\" palate_angle_deg=\"60.8\"/>\n",
    "    <p4 x=\"3.5\" z=\"-1.6\" teeth_height=\"0.6\" top_teeth_width=\"0.8\" bottom_teeth_width=\"0.8\" palate_height=\"1.4\" palate_angle_deg=\"60.8\"/>\n",
    "    <p5 x=\"4.15\" z=\"-1.4\" teeth_height=\"0.7\" top_teeth_width=\"0.7\" bottom_teeth_width=\"0.7\" palate_height=\"0.7\" palate_angle_deg=\"38.0\"/>\n",
    "    <p6 x=\"4.55\" z=\"-1.1\" teeth_height=\"0.8\" top_teeth_width=\"0.65\" bottom_teeth_width=\"0.3\" palate_height=\"0.15\" palate_angle_deg=\"23.4\"/>\n",
    "    <p7 x=\"4.7\" z=\"-0.6\" teeth_height=\"0.8\" top_teeth_width=\"0.8\" bottom_teeth_width=\"0.2\" palate_height=\"0.0\" palate_angle_deg=\"0.0\"/>\n",
    "    <p8 x=\"4.7\" z=\"0.0\" teeth_height=\"0.8\" top_teeth_width=\"0.85\" bottom_teeth_width=\"0.2\" palate_height=\"0.0\" palate_angle_deg=\"0.0\"/>\n",
    "  </palate>\n",
    "  <!--****************************************************************************-->\n",
    "  <jaw fulcrum_x=\"-6.5\" fulcrum_y=\"2.0\" rest_pos_x=\"0.0\" rest_pos_y=\"-1.2\" tooth_root_length=\"0.8\">\n",
    "    <p0 x=\"0.2\" z=\"-2.3\" teeth_height=\"0.5\"  top_teeth_width=\"1.05\" bottom_teeth_width=\"1.05\" jaw_height=\"1.5\" jaw_angle_deg=\"69.5\"/>\n",
    "    <p1 x=\"1.2\" z=\"-2.2\" teeth_height=\"0.5\"  top_teeth_width=\"1.1\" bottom_teeth_width=\"1.1\" jaw_height=\"1.5\" jaw_angle_deg=\"69.5\"/>\n",
    "    <p2 x=\"2.2\" z=\"-1.9\" teeth_height=\"0.5\"  top_teeth_width=\"1.05\" bottom_teeth_width=\"1.05\" jaw_height=\"1.5\" jaw_angle_deg=\"69.5\"/>\n",
    "    <p3 x=\"3.2\" z=\"-1.6\" teeth_height=\"0.5\"  top_teeth_width=\"0.9\" bottom_teeth_width=\"0.9\" jaw_height=\"1.5\" jaw_angle_deg=\"69.5\"/>\n",
    "    <p4 x=\"3.9\" z=\"-1.4\" teeth_height=\"0.5\"  top_teeth_width=\"0.75\" bottom_teeth_width=\"0.75\" jaw_height=\"1.0\" jaw_angle_deg=\"42.2\"/>\n",
    "    <p5 x=\"4.3\" z=\"-1.1\" teeth_height=\"0.55\"  top_teeth_width=\"0.6\" bottom_teeth_width=\"0.7\" jaw_height=\"0.4\" jaw_angle_deg=\"35.8\"/>\n",
    "    <p6 x=\"4.5\" z=\"-0.7\" teeth_height=\"0.6\"  top_teeth_width=\"0.3\" bottom_teeth_width=\"0.8\" jaw_height=\"0.13\" jaw_angle_deg=\"31.4\"/>\n",
    "    <p7 x=\"4.55\" z=\"-0.5\" teeth_height=\"0.7\"  top_teeth_width=\"0.2\" bottom_teeth_width=\"0.9\" jaw_height=\"0.0\" jaw_angle_deg=\"0.0\"/>\n",
    "    <p8 x=\"4.55\" z=\"0.0\" teeth_height=\"0.7\"  top_teeth_width=\"0.2\" bottom_teeth_width=\"0.9\" jaw_height=\"0.0\" jaw_angle_deg=\"0.0\"/>\n",
    "  </jaw>\n",
    "  <!--****************************************************************************-->\n",
    "  <tongue>\n",
    "    <tip radius=\"0.2000\"/>\n",
    "    <body radius_x=\"1.8000\" radius_y=\"1.8000\"/>\n",
    "    <root automatic_calc=\"1\" trx_slope=\"0.938\" trx_intercept=\"-5.11\" try_slope=\"0.831\" try_intercept=\"-3.03\"/>\n",
    "  </tongue>\n",
    "  <!--****************************************************************************-->\n",
    "  <lips width=\"1.3\"/>\n",
    "  <!--****************************************************************************-->\n",
    "  <velum velum_angle_deg=\"50.0\" uvula_width=\"0.7\" uvula_height=\"0.9\" uvula_depth=\"0.7\" max_nasal_port_area=\"2.0\" >\n",
    "    <low points=\"-1.25 -0.7 -1 -0.3 -0.7 0 -0.3 0.35 0 0.55 \"/>\n",
    "    <mid points=\"-1.75 0 -1.55 0.3 -1.15 0.5 -0.6 0.7 0 0.87 \"/>\n",
    "    <high points=\"-1.75 0.5 -1.5 0.95 -1.1 1.2 -0.6 1.25 0 1.3 \"/>\n",
    "  </velum>\n",
    "  <!--****************************************************************************-->\n",
    "  <pharynx fulcrum_x=\"-2.372\" fulcrum_y=\"1.214\" rotation_angle_deg=\"-98.0\" top_rib_y=\"-1.4\" upper_depth=\"3.8\" lower_depth=\"3.4\" back_side_width=\"1.5\"/>\n",
    "  <!--****************************************************************************-->\n",
    "  <larynx upper_depth=\"1.0\" lower_depth=\"1.0\" epiglottis_width=\"0.5\" epiglottis_height=\"1.6\" epiglottis_depth=\"1.4\" epiglottis_angle_deg=\"100.0\">\n",
    "    <narrow points=\"1.8 0 1.05 -0.2 1.55 -1.2 2.68 -3.2 1.48 -3.2 1.1 -1.2 0 -1 0 0 \"/>\n",
    "    <wide points=\"3.3 0 2.13 -0.2 1.9 -1.2 2.68 -3.2 1.48 -3.2 1.45 -1.2 0 -1 0 0 \"/>\n",
    "  </larynx>\n",
    "  <piriform_fossa length = \"2.5\" volume = \"1.5\"/>\n",
    "  <subglottal_cavity length=\"23.0\"/>\n",
    "  <nasal_cavity length=\"11.4\"/>\n",
    "  <!--****************************************************************************-->\n",
    "  <param index=\"0\"  name=\"HX\"  description=\"Hyoid position (horz.)\"  unit=\"cm\"   min=\"0.0\"  max=\"1.0\"  neutral=\"1.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"1\"  name=\"HY\"  description=\"Hyoid position (vert.)\"  unit=\"cm\"   min=\"-6.0\" max=\"-3.5\" neutral=\"-4.75\" positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"2\"  name=\"JX\"  description=\"Jaw position (horz.)\"    unit=\"cm\"   min=\"-0.5\" max=\"0.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"3\"  name=\"JA\"  description=\"Jaw angle\"               unit=\"deg.\" min=\"-7.0\" max=\"0.0\"  neutral=\"-2.0\"  positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"4\"  name=\"LP\"  description=\"Lip protrusion\"          unit=\"cm\"   min=\"-1.0\" max=\"1.0\"  neutral=\"-0.07\" positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"5\"  name=\"LD\"  description=\"Lip distance\"            unit=\"cm\"   min=\"-2.0\" max=\"4.0\"  neutral=\"0.95\"  positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"6\"  name=\"VS\"  description=\"Velum shape\"             unit=\"\"     min=\"0.0\"  max=\"1.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"7\"  name=\"VO\"  description=\"Velum opening\"           unit=\"cm^2\" min=\"-0.1\" max=\"1.0\"  neutral=\"-0.1\"  positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"8\"  name=\"TCX\" description=\"Tongue body (horz.)\"     unit=\"cm\"   min=\"-3.0\" max=\"4.0\"  neutral=\"-0.4\"  positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"9\"  name=\"TCY\" description=\"Tongue body (vert.)\"     unit=\"cm\"   min=\"-3.0\" max=\"1.0\"  neutral=\"-1.46\" positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"10\" name=\"TTX\" description=\"Tongue tip (horz.)\"      unit=\"cm\"   min=\"1.5\"  max=\"5.5\"  neutral=\"3.5\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"11\" name=\"TTY\" description=\"Tongue tip (vert.)\"      unit=\"cm\"   min=\"-3.0\" max=\"2.5\"  neutral=\"-1.0\"  positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"12\" name=\"TBX\" description=\"Tongue blade (horz.)\"    unit=\"cm\"   min=\"-3.0\" max=\"4.0\"  neutral=\"2.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"13\" name=\"TBY\" description=\"Tongue blade (vert.)\"    unit=\"cm\"   min=\"-3.0\" max=\"5.0\"  neutral=\"0.5\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"14\" name=\"TRX\" description=\"Tongue root (horz.)\"     unit=\"cm\"   min=\"-4.0\" max=\"2.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"15\" name=\"TRY\" description=\"Tongue root (vert.)\"     unit=\"cm\"   min=\"-6.0\" max=\"0.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"16\" name=\"TS1\" description=\"Tongue side elevation 1\" unit=\"cm\"   min=\"0.0\"  max=\"1.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"17\" name=\"TS2\" description=\"Tongue side elevation 2\" unit=\"cm\"   min=\"0.0\"  max=\"1.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "  <param index=\"18\" name=\"TS3\" description=\"Tongue side elevation 3\" unit=\"cm\"   min=\"-1.0\" max=\"1.0\"  neutral=\"0.0\"   positive_velocity_factor=\"1.0\" negative_velocity_factor=\"1.0\"/>\n",
    "</anatomy>"
);
