//! Writing the speaker file: JD3 with the new shapes added.
//!
//! The ported writer (vtl::speaker::speaker_xml) writes what the C++ writes, two bugs included:
//! the vocal tract parameters of the anatomy without their `unit` attribute, which the reader
//! requires, and `<glottis_models` without its `>`. A file written that way does not load. This
//! is the same writer with both fixed (crates/vtl stays as the C++ is).

use vtl::glottis::Glottis;
use vtl::speaker::Speaker;
use vtl::vocal_tract::{Shape, VocalTract};
use vtl::xml::XmlHelper;

/// The anatomy's <param index=...> lines with the unit of each parameter added after its
/// description, as VocalTractLab's own speaker files have it.
fn add_param_units(vocal_tract_xml: &str, vt: &VocalTract) -> String {
    let mut out = String::with_capacity(vocal_tract_xml.len() + 1024);
    for line in vocal_tract_xml.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("<param index=\"") {
            let index: usize = rest.split('"').next().and_then(|s| s.parse().ok()).expect("a param index");
            let k = line.find("  min=\"").expect("a min attribute");
            out.push_str(&line[..k]);
            out.push_str(&format!("  unit=\"{}\"", vt.param[index].unit));
            out.push_str(&line[k..]);
        } else {
            out.push_str(line);
        }
    }
    out
}

/// The speaker file's text for the vocal tract and the glottis models.
pub fn speaker_xml(vt: &VocalTract, glottis_models: &mut [Box<dyn Glottis>], selected_glottis: usize) -> Result<String, String> {
    let mut xml = String::new();
    xml.push_str("<speaker>\n");

    let mut v = String::new();
    vt.write_to_xml(&mut v, 0);
    xml.push_str(&add_param_units(&v, vt));

    xml.push_str("<glottis_models>\n");
    for (i, g) in glottis_models.iter_mut().enumerate() {
        g.write_to_xml(&mut xml, 0, i == selected_glottis);
    }
    xml.push_str("</glottis_models>\n");
    xml.push_str("</speaker>\n");

    XmlHelper::format_xml_string(&xml)
}

/// The speaker with the given shapes added to (or replacing those of the same name in) its
/// vocal tract, written to `path`.
pub fn write_speaker_with_shapes(base: &mut Speaker, shapes: &[Shape], path: &str) -> Result<(), String> {
    for s in shapes {
        let k = base.vocal_tract.get_shape_index(&s.name);
        if k >= 0 {
            base.vocal_tract.shapes[k as usize] = s.clone();
        } else {
            base.vocal_tract.shapes.push(s.clone());
        }
    }
    let selected = base.selected_glottis;
    let xml = speaker_xml(&base.vocal_tract, &mut base.glottis_models, selected)?;
    std::fs::write(path, xml).map_err(|e| format!("cannot write {path}: {e}"))
}
