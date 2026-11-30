// Port of Speaker.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3; author Simon Stone).
//
// A speaker file: the vocal tract model (anatomy and shapes) and the glottis models, one of them
// selected. Differences in form:
// - The C++ Speaker keeps pointers it does not own (and never deletes); here it owns its models.
//   The empty Speaker() (a null vocal tract) is not ported: a Speaker is made from its models
//   (new) or from a file (from_file).
// - read() returns Err where the C++ throws (an XML file that does not parse, a glottis model
//   that the factory refuses, a model without a `selected` attribute), and also where it prints
//   an error and returns (the vocal tract cannot be read; the C++ then leaves a null vocal tract
//   behind) or dereferences a null pointer (no <vocal_tract_model>).
// - The vocal tract is boxed (it is about 100 kB).
// - save() needs `&mut self`: writing a glottis model declares its state as saved (the C++ does
//   that through a pointer from a const function).

use crate::glottis::{make_glottis_from_xml, Glottis};
use crate::vocal_tract::VocalTract;
use crate::xml::{xml_errors_text, xml_parse_file, XmlHelper};

pub struct Speaker {
    /// The glottis models.
    pub glottis_models: Vec<Box<dyn Glottis>>,
    /// Index of the currently selected model in glottis_models.
    pub selected_glottis: usize,
    pub vocal_tract: Box<VocalTract>,
}

impl Speaker {
    /// A Speaker from existing models.
    pub fn new(vocal_tract: Box<VocalTract>, glottis_models: Vec<Box<dyn Glottis>>, selected_glottis: usize) -> Self {
        Speaker { glottis_models, selected_glottis, vocal_tract }
    }

    /// A Speaker read from a speaker file (the vocal tract is calculated for its parameters).
    pub fn from_file(path: &str) -> Result<Self, String> {
        let mut s = Speaker::new(Box::new(VocalTract::new()), Vec::new(), 0);
        s.read(path)?;
        Ok(s)
    }

    /// Adds a glottis model; returns the number of models after the addition.
    pub fn add_glottis_model(&mut self, new_model: Box<dyn Glottis>) -> usize {
        self.glottis_models.push(new_model);
        self.glottis_models.len()
    }

    pub fn get_glottis_models(&self) -> &[Box<dyn Glottis>] {
        &self.glottis_models
    }

    pub fn get_selected_glottis(&self) -> usize {
        self.selected_glottis
    }

    pub fn set_glottis_models(&mut self, new_models: Vec<Box<dyn Glottis>>) {
        self.glottis_models = new_models;
    }

    pub fn set_selected_glottis(&mut self, idx: usize) {
        self.selected_glottis = idx;
    }

    pub fn set_vocal_tract(&mut self, new_model: Box<VocalTract>) {
        self.vocal_tract = new_model;
    }

    pub fn get_vocal_tract(&self) -> &VocalTract {
        &self.vocal_tract
    }

    /// The speaker in XML (what save() writes).
    pub fn to_xml(&mut self) -> Result<String, String> {
        speaker_xml(&self.vocal_tract, &mut self.glottis_models, self.selected_glottis)
    }

    /// Reads the speaker from an XML file: the glottis models (if there are any; otherwise the
    /// current ones stay), then the vocal tract anatomy and shapes, and calculates the vocal tract.
    pub fn read(&mut self, path: &str) -> Result<(), String> {
        // Load the XML data from the speaker file.
        let mut xml_errors = Vec::new();
        let root_node = match xml_parse_file(path, "speaker", Some(&mut xml_errors)) {
            Some(n) => n,
            None => {
                print!("{}", xml_errors_text(&xml_errors));
                return Err(format!("[SpeakerFile::read()] Could not parse file {path}"));
            }
        };

        // Load the data for the glottis models.
        match root_node.get_child_element("glottis_models", 0) {
            Some(glottis_models_node) => {
                self.glottis_models.clear();
                for node in glottis_models_node.child_element.iter() {
                    // Create a new glottis from the XML item and add it to the list.
                    let new_glottis = make_glottis_from_xml(node).map_err(|e| e.to_string())?;
                    if node.get_attribute_int("selected").map_err(|e| e.what())? == 1 {
                        self.selected_glottis = self.glottis_models.len();
                    }
                    self.glottis_models.push(new_glottis);
                }
            }
            None => println!("Warning: No glottis model data found in the speaker file {path}!"),
        }

        // Load the vocal tract anatomy and vocal tract shapes.
        // C++: a missing <vocal_tract_model> dereferences a null pointer.
        let vocal_tract_node = root_node
            .get_child_element("vocal_tract_model", 0)
            .ok_or_else(|| format!("No <vocal_tract_model> in {path}."))?;
        match VocalTract::from_xml(vocal_tract_node) {
            Ok(vt) => {
                *self.vocal_tract = vt;
                self.vocal_tract.calculate_all();
                Ok(())
            }
            Err(e) => {
                println!("{e}");
                println!("Error reading the anatomy data from {path}.");
                Err(format!("Error reading the anatomy data from {path}: {e}"))
            }
        }
    }

    /// Saves the speaker to an XML file.
    pub fn save(&mut self, path: &str) -> Result<(), String> {
        let xml = self.to_xml()?;
        std::fs::write(path, xml).map_err(|_| format!("[Speaker::save()] Could not open {path}for writing!"))
    }
}

/// Speaker::save(ostream&) for the given models: the speaker file's text. Err where the C++
/// formatter throws (it cannot for what is written here).
pub fn speaker_xml(
    vocal_tract: &VocalTract,
    glottis_models: &mut [Box<dyn Glottis>],
    selected_glottis: usize,
) -> Result<String, String> {
    let mut xml = String::new();
    xml.push_str("<speaker>\n");

    // The vocal tract leaves the C++ stream at setprecision(4); nothing below writes a double
    // through the stream (the glottis models sprintf theirs), so that changes nothing here.
    vocal_tract.write_to_xml(&mut xml, 0);

    // C++: the opening tag lacks its '>' (kept, so the file is the same).
    xml.push_str("<glottis_models\n");

    for (i, g) in glottis_models.iter_mut().enumerate() {
        g.write_to_xml(&mut xml, 0, i == selected_glottis);
    }

    xml.push_str("</glottis_models>\n");
    xml.push_str("</speaker>\n");

    XmlHelper::format_xml_string(&xml)
}
