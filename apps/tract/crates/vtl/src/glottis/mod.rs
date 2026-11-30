// Port of Glottis.cpp/.h and GlottisFactory.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! The glottis models. The C++ base class `Glottis` is the trait [`Glottis`] (its virtual
//! functions, and the base functions that call them) plus the struct [`GlottisBase`] (its data and
//! the functions that need no model). The three models are [`GeometricGlottis`],
//! [`TwoMassModel`] and [`TriangularGlottis`]; the factory functions (`GlottisFactory`) make one
//! by type, by name, or from a `<glottis_model>` node of a speaker file.

pub mod geometric;
pub mod triangular;
pub mod two_mass;

pub use geometric::GeometricGlottis;
pub use triangular::TriangularGlottis;
pub use two_mass::TwoMassModel;

use crate::xml::{XmlException, XmlNode};
use std::any::Any;
use std::fmt;

/// Index of the fundamental frequency: always the first control parameter.
pub const FREQUENCY: usize = 0;
/// Index of the lung pressure: always the second control parameter.
pub const PRESSURE: usize = 1;
pub const MAX_CONTROL_PARAMS: usize = 32;
/// This constant should have the same value as the same constant in Tube.
pub const DEFAULT_ASPIRATION_STRENGTH_DB: f64 = -40.0;

// ----------------------------------------------------------------------------
// The data of the base class.
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub name: String,
    pub description: String,
    /// CGS unit of this parameter (used for its values)
    pub cgs_unit: String,
    /// userUnit = factor * cgsUnit
    pub factor: f64,
    /// Unit displayed for the user
    pub user_unit: String,
    pub min: f64,
    pub max: f64,
    pub neutral: f64,
    /// Current value of the parameter
    pub x: f64,
}

/// One row of a model's parameter table, as the C++ writes it:
/// { name, description, cgsUnit, factor, userUnit, min, max, neutral, x }.
pub(crate) type ParamRow = (&'static str, &'static str, &'static str, f64, &'static str, f64, f64, f64, f64);

/// A shape like "normal phonation", "breathy phonation", or "open glottis".
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub name: String,
    pub control_param: Vec<f64>,
}

/// Data of the last saved state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SavedState {
    pub static_param: Vec<f64>,
    pub shape: Vec<Shape>,
}

/// The data every glottis model has (the members of the C++ base class).
#[derive(Clone, Debug, Default)]
pub struct GlottisBase {
    pub static_param: Vec<Parameter>,
    pub control_param: Vec<Parameter>,
    pub derived_param: Vec<Parameter>,
    pub shape: Vec<Shape>,

    pub saved_state: SavedState,

    // C++: hasStoredControlParams is never initialised (Glottis() = default), so a restore
    // before any store reads an indeterminate bool; here it starts false.
    has_stored_control_params: bool,
    stored_control_params: [f64; MAX_CONTROL_PARAMS],
}

impl GlottisBase {
    /// What each model's constructor does first: the parameters from its tables, each at its
    /// neutral value (whatever the table's x), and one shape "default" with the neutral values.
    pub(crate) fn from_tables(cp: &[ParamRow], sp: &[ParamRow], dp: &[ParamRow]) -> Self {
        let params = |rows: &[ParamRow]| -> Vec<Parameter> {
            rows.iter()
                .map(|&(name, description, cgs_unit, factor, user_unit, min, max, neutral, _x)| Parameter {
                    name: name.to_string(),
                    description: description.to_string(),
                    cgs_unit: cgs_unit.to_string(),
                    factor,
                    user_unit: user_unit.to_string(),
                    min,
                    max,
                    neutral,
                    x: neutral,
                })
                .collect()
        };

        let mut b = GlottisBase {
            control_param: params(cp),
            static_param: params(sp),
            derived_param: params(dp),
            ..Default::default()
        };

        // Create a shape for the default parameter values.
        let s = Shape {
            name: "default".to_string(),
            control_param: b.control_param.iter().map(|p| p.neutral).collect(),
        };
        b.shape.push(s);
        b
    }

    /// The shape with the given name, or None if a shape with that name is not in the list.
    pub fn get_shape(&self, name: &str) -> Option<&Shape> {
        self.shape.iter().find(|s| s.name == name)
    }

    pub fn get_shape_mut(&mut self, name: &str) -> Option<&mut Shape> {
        self.shape.iter_mut().find(|s| s.name == name)
    }

    /// The index of the glottis shape with the given name, or -1.
    pub fn get_shape_index(&self, name: &str) -> i32 {
        match self.shape.iter().position(|s| s.name == name) {
            Some(k) => k as i32,
            None => -1,
        }
    }

    /// Have any changes to the shapes been made since the last saving?
    pub fn has_unsaved_changes(&self) -> bool {
        if (self.saved_state.static_param.len() != self.static_param.len())
            || (self.saved_state.shape.len() != self.shape.len())
        {
            return true;
        }

        // Any changes in the static parameters ?
        for i in 0..self.static_param.len() {
            if self.static_param[i].x != self.saved_state.static_param[i] {
                return true;
            }
        }

        // Any changes in the shapes ?
        for i in 0..self.shape.len() {
            if (self.saved_state.shape[i].control_param.len() != self.control_param.len())
                || (self.saved_state.shape[i].name != self.shape[i].name)
            {
                return true;
            }

            for k in 0..self.control_param.len() {
                // C++: shape[i].controlParam[k] is read whatever its size (out of bounds if
                // shorter); here that panics.
                if self.saved_state.shape[i].control_param[k] != self.shape[i].control_param[k] {
                    return true;
                }
            }
        }

        // Return "no changes".
        false
    }

    /// Declare the current settings as the saved state.
    pub fn clear_unsaved_changes(&mut self) {
        self.saved_state.shape = self.shape.clone();
        self.saved_state.static_param = self.static_param.iter().map(|p| p.x).collect();
    }

    /// Prints the names and units of the control and derived parameters in a row.
    pub fn print_param_names(&self, os: &mut String) {
        for p in self.control_param.iter().chain(self.derived_param.iter()) {
            os.push_str(&format!("{}[{}] ", p.name, p.cgs_unit));
        }

        os.push_str("glottal_flow[cm^3/s] ");
        os.push_str("P_subglottal[dPa] ");
        os.push_str("P_intraglottal1[dPa] ");
        os.push_str("P_intraglottal2[dPa] ");
        os.push_str("P_supraglottal[dPa] ");
        os.push_str("mouth_flow[cm^3/s] ");
        os.push_str("nostril_flow[cm^3/s] ");
        os.push_str("skin_flow[cm^3/s] ");
        os.push_str("radiated_pressure[dPa] ");
        os.push('\n');
    }

    /// Prints the values of the control and derived parameters in a row, then the flow and the
    /// four pressure values (`glottal_pressure_dpa` has at least four).
    // C++: `os << fixed << setprecision(8)` stays set on the stream after the call.
    pub fn print_param_values(
        &self,
        os: &mut String,
        glottal_flow_cm3_s: f64,
        glottal_pressure_dpa: &[f64],
        mouth_flow_cm3_s: f64,
        nostril_flow_cm3_s: f64,
        skin_flow_cm3_s: f64,
        radiated_pressure_dpa: f64,
    ) {
        for p in self.control_param.iter().chain(self.derived_param.iter()) {
            os.push_str(&fixed(p.x, 8));
            os.push(' ');
        }

        // Add the current flow value and the four pressure values as last items in the row.
        for v in [
            glottal_flow_cm3_s,
            glottal_pressure_dpa[0],
            glottal_pressure_dpa[1],
            glottal_pressure_dpa[2],
            glottal_pressure_dpa[3],
            mouth_flow_cm3_s,
            nostril_flow_cm3_s,
            skin_flow_cm3_s,
        ] {
            os.push_str(&fixed(v, 8));
            os.push(' ');
        }
        os.push_str(&fixed(radiated_pressure_dpa, 8));
        os.push('\n');
    }
}

/// Restricts the values of all parameters in the given list to their range.
pub fn restrict_params(p: &mut [Parameter]) {
    for q in p.iter_mut() {
        if q.x < q.min {
            q.x = q.min;
        }
        if q.x > q.max {
            q.x = q.max;
        }
    }
}

/// printf("%.*f", precision, x): Rust's fixed-point formatting rounds as glibc's does and prints
/// infinities and -0 the same; NaN is "nan" or "-nan" as glibc writes it.
fn fixed(x: f64, precision: usize) -> String {
    if x.is_nan() {
        (if x.is_sign_negative() { "-nan" } else { "nan" }).to_string()
    } else {
        format!("{:.*}", precision, x)
    }
}

/// string(n, ' ') for an int n.
fn spaces(n: i32) -> String {
    // C++: a negative n becomes a huge size_t and throws std::length_error.
    " ".repeat(usize::try_from(n).expect("string(indent, ' ') with a negative indent"))
}

// ----------------------------------------------------------------------------
// The virtual functions, and the base functions that call them.
// ----------------------------------------------------------------------------

/// A glottis model.
pub trait Glottis: fmt::Debug + Send {
    /// The data of the base class.
    fn base(&self) -> &GlottisBase;
    fn base_mut(&mut self) -> &mut GlottisBase;
    /// A copy of this model in a new box.
    fn clone_box(&self) -> Box<dyn Glottis>;
    /// For a cast to the model's own type.
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// A descriptive name for this glottis type (the `type` in a speaker file).
    fn get_name(&self) -> &'static str;
    /// Stops the motion of the vocal folds.
    fn reset_motion(&mut self);
    /// Performs a time step of the simulation. Requires four pressure values: subglottal, lower
    /// glottis, upper glottis, supraglottal.
    fn inc_time(&mut self, time_increment_s: f64, pressure_dpa: &[f64; 4]);
    /// Calculates the current geometry (the derived parameters) from the static and control
    /// parameters and the state of the motion.
    fn calc_geometry(&mut self);
    /// The lengths and areas of the two glottal tube sections (each slice has at least two).
    fn get_tube_data(&self, length_cm: &mut [f64], area_cm2: &mut [f64]);
    /// The index of the control parameter that best represents the glottal aperture.
    fn get_aperture_param_index(&self) -> i32;

    /// The default value unless the model has its own.
    fn get_aspiration_strength_db(&self) -> f64 {
        DEFAULT_ASPIRATION_STRENGTH_DB
    }

    /// Writes the glottis data to XML and declares the current state as saved.
    fn write_to_xml(&mut self, os: &mut String, initial_indent: i32, is_selected: bool) -> bool {
        let name = self.get_name();
        let b = self.base_mut();
        let mut indent = initial_indent;

        // Open the glottis element.
        os.push_str(&format!(
            "{}<glottis_model type=\"{}\" selected=\"{}\">\n",
            spaces(indent),
            name,
            is_selected as i32
        ));
        indent += 2;

        // The static and the control parameters.
        // C++: each line is sprintf'd into char st[1024] (overflow for values beyond about 1e300).
        for (tag, params) in [("static_params", &b.static_param), ("control_params", &b.control_param)] {
            os.push_str(&format!("{}<{}>\n", spaces(indent), tag));
            indent += 2;

            for (i, p) in params.iter().enumerate() {
                os.push_str(&format!(
                    "{}<param index=\"{}\" name=\"{}\" description=\"{}\" unit=\"{}\" min=\"{}\" max=\"{}\" neutral=\"{}\"/>\n",
                    spaces(indent),
                    i,
                    p.name,
                    p.description,
                    p.cgs_unit,
                    fixed(p.min, 6),
                    fixed(p.max, 6),
                    fixed(p.neutral, 6)
                ));
            }

            indent -= 2;
            os.push_str(&format!("{}</{}>\n", spaces(indent), tag));
        }

        // The shapes.
        os.push_str(&format!("{}<shapes>\n", spaces(indent)));
        indent += 2;

        for s in b.shape.iter() {
            os.push_str(&format!("{}<shape name=\"{}\">\n", spaces(indent), s.name));
            indent += 2;

            for (i, p) in b.control_param.iter().enumerate() {
                os.push_str(&format!(
                    "{}<control_param name=\"{}\" value=\"{}\"/>\n",
                    spaces(indent),
                    p.name,
                    fixed(s.control_param[i], 6)
                ));
            }

            indent -= 2;
            os.push_str(&format!("{}</shape>\n", spaces(indent)));
        }

        indent -= 2;
        os.push_str(&format!("{}</shapes>\n", spaces(indent)));

        // Close the glottis element.
        indent -= 2;
        os.push_str(&format!("{}</glottis_model>\n", spaces(indent)));

        // Declare the current state as saved.
        b.clear_unsaved_changes();

        true
    }

    /// `os << glottis`: write_to_xml(os, 0, false).
    fn to_xml_string(&mut self) -> String {
        let mut os = String::new();
        self.write_to_xml(&mut os, 0, false);
        os
    }

    /// Reads the parameter ranges and the shapes from a `<glottis_model>` node, then stops the
    /// motion, calculates the geometry and declares the state as saved. Ok(false) where the C++
    /// prints an error and returns false (what was read so far stays); Err where it throws (a
    /// shape without a name attribute).
    fn read_from_xml(&mut self, root_node: &XmlNode) -> Result<bool, XmlException> {
        // Reads the name and range of one parameter definition.
        fn definition(node: &XmlNode) -> Result<(String, f64, f64, f64), XmlException> {
            let name = node.get_attribute_string("name")?;
            let min = node.get_attribute_double("min")?;
            let max = node.get_attribute_double("max")?;
            let neutral = node.get_attribute_double("neutral")?;
            Ok((name, min, max, neutral))
        }

        // The static and the control parameters.
        for (tag, which) in [("static_params", "static"), ("control_params", "control")] {
            let Some(param_node) = root_node.get_child_element(tag, 0) else {
                continue;
            };
            for node in param_node.child_element.iter() {
                let (name, min, max, neutral) = match definition(node) {
                    Ok(d) => d,
                    Err(e) => {
                        println!("Error: {}", e.what());
                        return Ok(false);
                    }
                };
                let b = self.base_mut();
                let params = if which == "static" { &mut b.static_param } else { &mut b.control_param };
                match params.iter_mut().find(|p| p.name == name) {
                    Some(p) => {
                        p.min = min;
                        p.max = max;
                        p.neutral = neutral;
                        p.x = neutral;
                    }
                    None => {
                        println!(
                            "Error: Could not read definition of {which} parameters of selected glottis model! One of the parameter names must be incorrect."
                        );
                        return Ok(false);
                    }
                }
            }
        }

        // The shapes.
        if let Some(shapes_node) = root_node.get_child_element("shapes", 0) {
            let b = self.base_mut();
            // Clear all current shapes
            b.shape.clear();

            let num_shapes = shapes_node.num_child_elements("shape");
            for i in 0..num_shapes {
                let shape_node = shapes_node.get_child_element("shape", i).unwrap();
                // C++: outside the try block, so a missing name throws out of readFromXml.
                let mut s = Shape {
                    name: shape_node.get_attribute_string("name")?,
                    // Init default values for the shape to read in.
                    control_param: b.control_param.iter().map(|p| p.neutral).collect(),
                };

                if s.name.is_empty() {
                    println!("Error: Invalid glottis shape element. The shape name is missing!");
                    return Ok(false);
                }

                // Run through all control parameter values
                let num_params = shape_node.num_child_elements("control_param");
                for k in 0..num_params {
                    let node = shape_node.get_child_element("control_param", k).unwrap();
                    let read = || -> Result<(String, f64), XmlException> {
                        Ok((node.get_attribute_string("name")?, node.get_attribute_double("value")?))
                    };
                    let (name, value) = match read() {
                        Ok(v) => v,
                        Err(e) => {
                            println!("Error: {}", e.what());
                            return Ok(false);
                        }
                    };
                    match b.control_param.iter().position(|p| p.name == name) {
                        Some(n) => s.control_param[n] = value,
                        None => {
                            println!("Error: Could not read control paramter values in glottis shape: {} !", s.name);
                            return Ok(false);
                        }
                    }
                }

                // Add the read shape to the shapes list.
                b.shape.push(s);
            }
        }

        // Calculate the geometry with the loaded data.
        self.reset_motion();
        self.calc_geometry();

        // Declare the current state as saved.
        self.base_mut().clear_unsaved_changes();

        Ok(true)
    }

    /// Temporarily store (cache) the control parameter values, so that they can be restored later.
    fn store_control_params(&mut self) {
        let b = self.base_mut();
        b.has_stored_control_params = true;
        for i in 0..b.control_param.len() {
            b.stored_control_params[i] = b.control_param[i].x;
        }
    }

    /// Restore the temporarily stored (cached) control parameter values, and calculate the
    /// geometry with them.
    fn restore_control_params(&mut self) {
        let b = self.base_mut();
        if !b.has_stored_control_params {
            return;
        }

        for i in 0..b.control_param.len() {
            b.control_param[i].x = b.stored_control_params[i];
        }
        b.has_stored_control_params = false;

        self.calc_geometry();
    }
}

impl Clone for Box<dyn Glottis> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

// ----------------------------------------------------------------------------
// GlottisFactory.
// ----------------------------------------------------------------------------

/// The glottis models (enum GlottisModel).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlottisModel {
    GeometricGlottis = 0,
    TwoMassModel = 1,
    TriangularGlottis = 2,
}

pub const NUM_GLOTTIS_MODELS: usize = 3;

impl GlottisModel {
    /// All models in the order of the enum.
    pub const ALL: [GlottisModel; NUM_GLOTTIS_MODELS] =
        [GlottisModel::GeometricGlottis, GlottisModel::TwoMassModel, GlottisModel::TriangularGlottis];
}

/// What the factory throws: std::invalid_argument for an unknown name, or an XML exception (a
/// `<glottis_model>` without a type, or a shape without a name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlottisError {
    InvalidArgument(String),
    Xml(XmlException),
}

impl fmt::Display for GlottisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GlottisError::InvalidArgument(m) => f.write_str(m),
            GlottisError::Xml(e) => f.write_str(&e.what()),
        }
    }
}

impl std::error::Error for GlottisError {}

impl From<XmlException> for GlottisError {
    fn from(e: XmlException) -> Self {
        GlottisError::Xml(e)
    }
}

/// glottis_name_to_enum: the model with the given name (the `type` in a speaker file).
pub fn glottis_name_to_enum(name: &str) -> Option<GlottisModel> {
    match name {
        "Geometric glottis" => Some(GlottisModel::GeometricGlottis),
        "Two-mass model" => Some(GlottisModel::TwoMassModel),
        "Triangular glottis" => Some(GlottisModel::TriangularGlottis),
        _ => None,
    }
}

/// A default glottis of the given type.
// C++: an int that is not a GlottisModel throws std::invalid_argument; the enum here cannot be one.
pub fn make_glottis(model: GlottisModel) -> Box<dyn Glottis> {
    match model {
        GlottisModel::GeometricGlottis => Box::new(GeometricGlottis::new()),
        GlottisModel::TwoMassModel => Box::new(TwoMassModel::new()),
        GlottisModel::TriangularGlottis => Box::new(TriangularGlottis::new()),
    }
}

/// A glottis of the given type, initialised from a `<glottis_model>` node (read_from_xml's
/// false is ignored, as the C++ constructors ignore it).
pub fn make_glottis_with_xml(model: GlottisModel, xml: &XmlNode) -> Result<Box<dyn Glottis>, GlottisError> {
    Ok(match model {
        GlottisModel::GeometricGlottis => Box::new(GeometricGlottis::from_xml(xml)?),
        GlottisModel::TwoMassModel => Box::new(TwoMassModel::from_xml(xml)?),
        GlottisModel::TriangularGlottis => Box::new(TriangularGlottis::from_xml(xml)?),
    })
}

fn model_by_name(name: &str) -> Result<GlottisModel, GlottisError> {
    glottis_name_to_enum(name).ok_or_else(|| {
        GlottisError::InvalidArgument(format!("[GlottisFactory::makeGlottis()] Invalid glottis name: {name}"))
    })
}

/// A default glottis of the type with the given name.
pub fn make_glottis_by_name(name: &str) -> Result<Box<dyn Glottis>, GlottisError> {
    Ok(make_glottis(model_by_name(name)?))
}

/// A glottis of the type with the given name, initialised from a `<glottis_model>` node.
pub fn make_glottis_by_name_with_xml(name: &str, xml: &XmlNode) -> Result<Box<dyn Glottis>, GlottisError> {
    make_glottis_with_xml(model_by_name(name)?, xml)
}

/// The glottis a `<glottis_model>` node describes: its type attribute names the model.
pub fn make_glottis_from_xml(xml: &XmlNode) -> Result<Box<dyn Glottis>, GlottisError> {
    let name = xml.get_attribute_string("type")?;
    make_glottis_by_name_with_xml(&name, xml)
}
