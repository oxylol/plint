// Port of XmlNode.cpp/.h, XmlHelper.cpp/.h and XmlExceptions.h from VocalTractLab
// (Peter Birkholz, GPL-3).
//
// VocalTractLab's own small XML parser and writer, so that files read and written match the
// C++ byte for byte. Differences in form:
// - The C++ child lists hold pointers to the same nodes; here they share them as Rc<XmlNode>.
//   The C++ `parent` pointer is not kept: it is only read by toXmlString()'s self-check, which
//   cannot fail for a tree built by the parser.
// - Exceptions are Results: XmlException for what derives from it in the C++, XmlFailure for
//   XmlHelper, which throws std::string as well.
// - The parser works on the bytes of the input and cuts it only at ASCII characters, so the
//   strings it makes are valid UTF-8; a file that is not UTF-8 is read lossily.

use std::fmt;
use std::rc::Rc;

/// An error detected during parsing. `line` holds the character position until the positions
/// are decoded into line and column numbers at the end of xml_parse_string().
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlError {
    pub line: i32,
    pub column: i32,
    pub text: String,
}

/// An attribute of an XML element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmlAttribute {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeType {
    Element,
    Text,
    /// Declaration nodes, comments, CDATA nodes, etc.
    Other,
}

// ----------------------------------------------------------------------------
// XmlExceptions.h
// ----------------------------------------------------------------------------

/// The custom XML exceptions (XmlException and the classes derived from it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XmlException {
    /// XmlException() or XmlException(msg).
    Exception(String),
    /// XmlAttributeNotFound(attribute).
    AttributeNotFound(String),
    /// XmlBadAttribute.
    BadAttribute,
}

impl XmlException {
    /// XmlException() = default.
    pub fn new() -> Self {
        XmlException::Exception("An XML exception occurred!".to_string())
    }

    pub fn with_message(msg: &str) -> Self {
        XmlException::Exception(msg.to_string())
    }

    // C++: XmlAttributeNotFound::what() returns c_str() of a temporary string (a dangling
    // pointer); this is the text it means.
    pub fn what(&self) -> String {
        match self {
            XmlException::Exception(m) => m.clone(),
            XmlException::AttributeNotFound(a) => format!("Tag '{}' could not be found in node!", a),
            XmlException::BadAttribute => "Attribute could not be converted to expected type!".to_string(),
        }
    }
}

impl Default for XmlException {
    fn default() -> Self {
        XmlException::new()
    }
}

impl fmt::Display for XmlException {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.what())
    }
}

impl std::error::Error for XmlException {}

/// What XmlHelper throws: a std::string, or an XmlException passed on from XmlNode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XmlFailure {
    Message(String),
    Exception(XmlException),
}

impl fmt::Display for XmlFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            XmlFailure::Message(m) => f.write_str(m),
            XmlFailure::Exception(e) => f.write_str(&e.what()),
        }
    }
}

impl std::error::Error for XmlFailure {}

// ----------------------------------------------------------------------------
// XmlNode.
// ----------------------------------------------------------------------------

/// An XML node.
#[derive(Clone, Debug, PartialEq)]
pub struct XmlNode {
    pub node_type: NodeType,

    // Exclusively used in ELEMENT nodes.
    pub name: String,
    /// All child nodes.
    pub child: Vec<Rc<XmlNode>>,
    /// Only the element child nodes.
    pub child_element: Vec<Rc<XmlNode>>,
    pub attribute: Vec<XmlAttribute>,

    // Exclusively used in TEXT and OTHER nodes (leaf nodes without children or attributes).
    pub text: String,
}

type Errors<'a> = Option<&'a mut Vec<XmlError>>;

fn push_error(errors: &mut Errors, pos: i32, text: String) {
    if let Some(e) = errors.as_mut() {
        e.push(XmlError { line: pos, column: 0, text });
    }
}

fn to_string(bytes: &[u8]) -> String {
    // The parser cuts at ASCII characters, so the bytes of a &str stay valid UTF-8, with one
    // exception: the content of an element that is not closed stops one byte before the end of
    // the input. That element is then discarded with an error, so a lossy text does no harm.
    String::from_utf8(bytes.to_vec()).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// Parses the XML input text and returns the root element: the first element with the given
/// tag. With an error, or without such a root element, it returns None (when errors are
/// collected; without, the element is returned anyway).
pub fn xml_parse_string(input: &str, tag: &str, mut errors: Option<&mut Vec<XmlError>>) -> Option<XmlNode> {
    let input_b = input.as_bytes();
    let mut pos: i32 = 0;
    let mut node: Option<XmlNode> = None;
    let mut check_next_element = true;

    while check_next_element {
        node = parse_element(input_b, &mut pos, &mut errors);
        match &node {
            None => check_next_element = false,
            Some(n) => {
                if n.name == tag {
                    check_next_element = false;
                } else {
                    // This is not the element tag that we want!
                    node = None;
                }
            }
        }
    }

    // If a root element with the given name was not found -> error.
    if node.is_none() {
        if let Some(e) = errors.as_mut() {
            e.push(XmlError { line: 0, column: 0, text: format!("No valid root element '{}' found!", tag) });
        }
    }

    // Calculate the line and column numbers of the error messages.
    if let Some(e) = errors {
        decode_error_positions(input_b, e);

        // In the case of any errors, always return None.
        if !e.is_empty() {
            node = None;
        }
    }

    node
}

/// As xml_parse_string(), but parses a file (read line by line, each line ending in "\n").
pub fn xml_parse_file(file_name: &str, tag: &str, errors: Option<&mut Vec<XmlError>>) -> Option<XmlNode> {
    match std::fs::read(file_name) {
        Ok(bytes) => {
            // getline() until eof, each line with "\n" appended: the content plus one "\n".
            let mut text = String::from_utf8_lossy(&bytes).into_owned();
            text.push('\n');
            xml_parse_string(&text, tag, errors)
        }
        Err(_) => {
            println!("Error: File {} could not be opened!", file_name);
            None
        }
    }
}

/// What xml_print_errors() prints.
pub fn xml_errors_text(errors: &[XmlError]) -> String {
    let mut s = String::new();
    if !errors.is_empty() {
        s.push_str("====== XML errors ======\n");
        for e in errors {
            s.push_str(&format!("ln {},col {}: {}\n", e.line, e.column, e.text));
        }
        s.push('\n');
    }
    s
}

/// Prints the list with errors encountered during parsing an XML document.
pub fn xml_print_errors(errors: &[XmlError]) {
    print!("{}", xml_errors_text(errors));
}

/// What xml_test() prints.
pub fn xml_test_text() -> String {
    let mut errors = Vec::new();

    let input = "<glottis type=\"Titze\" selected=\"1\">\n\
                 \x20 <static-params>\n\
                 \x20   <param index=\"0\" name=\"Cord rest thickness\" /> \n\
                 \x20   <param index=\"1\" name=\"Cord rest length\" /> \n\
                 \x20 </static-params>\n\
                 \x20 <control-params>\n\
                 \x20   <param index=\"0\" name=\"f0\" /> \n\
                 \x20   <param index=\"1\" name=\"Subglottal pressure\" /> \n\
                 \x20 </control-params>\n\
                 \x20 <shapes>\n\
                 \x20   <shape name=\"default\">\n\
                 \x20     <control-param index=\"0\" value=\"120.000000\" /> \n\
                 \x20     <control-param index=\"1\" value=\"800.000000\" /> \n\
                 \x20   </shape>\n\
                 \x20 </shapes>\n\
                 </glottis>\n";

    let mut out = String::new();
    out.push_str("Original XML-string\n");
    out.push_str("===================\n\n");
    out.push_str(input);

    // Parse and reconstruct the original XML input text.
    let root_node = xml_parse_string(input, "glottis", Some(&mut errors));

    out.push_str("\nReconstructed XML-string\n");
    out.push_str("========================\n\n");

    match &root_node {
        Some(n) => out.push_str(&n.to_xml_string()),
        None => out.push_str("No root node returned.\n"),
    }

    // Print the list with errors.
    out.push_str(&xml_errors_text(&errors));
    out
}

/// The unit test: prints xml_test_text().
pub fn xml_test() {
    print!("{}", xml_test_text());
}

/// Called with pos outside a <...> tag, at or before the left angle bracket of the start tag.
/// Returns with pos one character after the right angle bracket of the end tag (</tagName>) or
/// of the empty tag <tagName .../>.
fn parse_element(input: &[u8], pos: &mut i32, errors: &mut Errors) -> Option<XmlNode> {
    let input_length = input.len() as i32;
    let at = |p: i32| input[p as usize];

    // Find the opening left angle bracket of the start tag.
    while (*pos < input_length) && (at(*pos) != b'<') {
        *pos += 1;
    }

    if *pos >= input_length {
        return None;
    }

    // A new node for the new element.
    let mut node = XmlNode::new(NodeType::Element);

    let start_tag_left_pos = *pos;
    *pos += 1; // just behind the opening angle bracket

    // The special elements without an end tag: <![CDATA[ ... ]]>, <!DOCTYPE ... >,
    // <?xml ... >, <!-- ... >.
    let mut has_end_tag = true;
    if (*pos < input_length) && ((at(*pos) == b'!') || (at(*pos) == b'?')) {
        has_end_tag = false;
        node.node_type = NodeType::Other;
    }

    // Find the closing right angle bracket of the start tag.
    while (*pos < input_length) && (at(*pos) != b'>') {
        // There is a nested node in the start tag.
        if at(*pos) == b'<' {
            if let Some(child_node) = parse_element(input, pos, errors) {
                node.child.push(Rc::new(child_node));
            }
        } else {
            *pos += 1;
        }
    }

    // Error: no right angle bracket closing the start tag found!
    if *pos >= input_length {
        push_error(errors, start_tag_left_pos, "Closing bracket '>' missing for start-tag!".to_string());
        return None;
    }

    let start_tag_right_pos = *pos;

    // Parse the start tag for the name and the attributes of a regular element; a special
    // element (OTHER) keeps its characters in the text field.
    if node.node_type == NodeType::Element {
        parse_start_tag(input, start_tag_left_pos, start_tag_right_pos, &mut node, errors);
    } else if node.node_type == NodeType::Other {
        // Names and attributes of the node stay empty.
        node.text = to_string(&input[start_tag_left_pos as usize..=start_tag_right_pos as usize]);
    }

    // Is the tag already closed at the end with "/>"? Then there is no end tag to look for.
    if (*pos > 0) && (at(*pos - 1) == b'/') {
        has_end_tag = false;
    }

    // Go one position behind the closing bracket of the start tag before possibly leaving.
    *pos += 1;

    if !has_end_tag {
        return Some(node);
    }

    // This element should have an end tag. Search for it, collecting the content text(s) and
    // sub-elements of the element.
    let mut text: Vec<u8> = Vec::with_capacity(1024);

    while (*pos + 1 < input_length) && ((at(*pos) != b'<') || (at(*pos + 1) != b'/')) {
        if at(*pos) == b'<' {
            // A child element begins in the content part: first write out a text child node.
            text = condense_white_space(&text);
            if !text.is_empty() {
                let mut text_node = XmlNode::new(NodeType::Text);
                text_node.text = to_string(&text);
                node.child.push(Rc::new(text_node));
                text.clear();
            }

            if let Some(child_node) = parse_element(input, pos, errors) {
                node.child.push(Rc::new(child_node));
            }
        } else {
            // Collect normal text chars for text child nodes.
            text.push(at(*pos));
            *pos += 1;
        }
    }

    // A final text child node.
    text = condense_white_space(&text);
    if !text.is_empty() {
        let mut text_node = XmlNode::new(NodeType::Text);
        text_node.text = to_string(&text);
        node.child.push(Rc::new(text_node));
    }

    // A separate list of the children that are sub-elements.
    for c in node.child.iter() {
        if c.node_type == NodeType::Element {
            node.child_element.push(Rc::clone(c));
        }
    }

    // Error: no end tag of the element found.
    if *pos + 1 >= input_length {
        push_error(errors, start_tag_left_pos, format!("End-tag '</...>' missing for the element '{}'!", node.name));
        return None;
    }

    let end_tag_left_pos = *pos;
    *pos += 1;

    // Find the closing right angle bracket of the end tag.
    while (*pos < input_length) && (at(*pos) != b'>') {
        *pos += 1;
    }

    // Error: no right angle bracket closing the end tag found!
    if *pos >= input_length {
        push_error(errors, end_tag_left_pos, "Closing bracket '>' missing for end-tag!".to_string());
        return None;
    }

    let end_tag_right_pos = *pos;
    // Go to the position right after the closing bracket.
    *pos += 1;

    // The names in the start tag and the end tag must be equal. Skip the '</' of the end tag.
    let mut x = end_tag_left_pos + 2;
    let end_tag_name = get_next_token(input, &mut x, end_tag_right_pos - 1, errors);

    if end_tag_name != node.name {
        push_error(
            errors,
            end_tag_left_pos,
            format!(
                "Element names are not equal in the start-tag and the end-tag ('{}' vs. '{}') !",
                node.name, end_tag_name
            ),
        );
        return None;
    }

    Some(node)
}

/// Parses the start tag between startPos and endPos and sets the name and the attributes of
/// the element.
fn parse_start_tag(input: &[u8], start_pos: i32, end_pos: i32, element: &mut XmlNode, errors: &mut Errors) {
    // Skip the leading '<' character.
    let mut pos = start_pos + 1;

    // The name of the element.
    element.name = get_next_token(input, &mut pos, end_pos - 1, errors);

    if !is_valid_name(&element.name) {
        push_error(errors, start_pos + 1, format!("'{}' is not a valid element name!", element.name));
    }

    // The attribute-value pairs.
    loop {
        let att_name = get_next_token(input, &mut pos, end_pos - 1, errors);
        if att_name.is_empty() {
            break;
        }

        if !is_valid_name(&att_name) && (att_name != "/") {
            push_error(errors, pos, format!("'{}' is not a valid attribute name!", att_name));
            break;
        }

        let equal_sign = get_next_token(input, &mut pos, end_pos - 1, errors);
        let att_value = get_next_token(input, &mut pos, end_pos - 1, errors);

        if equal_sign == "=" {
            element.attribute.push(XmlAttribute { name: att_name, value: att_value });
        } else if att_name != "/" {
            // In empty elements, the '/' just before the closing '>' is taken for an attribute
            // name.
            push_error(
                errors,
                pos,
                format!("Invalid attribute definition ({} : {} : {})!", att_name, equal_sign, att_value),
            );
            break;
        }
    }
}

/// The next token between pos and endPos in a start tag or end tag: a regular name, a string
/// in single or double quotes (returned without them), or one of the characters = < > /.
/// White space between tokens is skipped. pos is moved right behind the token.
fn get_next_token(input: &[u8], pos: &mut i32, end_pos: i32, errors: &mut Errors) -> String {
    let at = |p: i32| input[p as usize];

    // Move to the next non-white-space char.
    while (*pos <= end_pos) && is_white_space_char(at(*pos)) {
        *pos += 1;
    }

    if *pos > end_pos {
        return String::new();
    }

    let mut token: Vec<u8> = Vec::with_capacity(256);
    let c = at(*pos);

    if (c == b'=') || (c == b'/') || (c == b'<') || (c == b'>') {
        // A special single character.
        token.push(c);
        *pos += 1;
    } else if c == b'\'' || c == b'"' {
        // A string between single or double quotes.
        *pos += 1;
        while (*pos <= end_pos) && (at(*pos) != c) {
            token.push(at(*pos));
            *pos += 1;
        }

        if *pos > end_pos {
            let text = if c == b'\'' {
                "End quote (') for attribute value missing!"
            } else {
                "End quote (\") for attribute value missing!"
            };
            push_error(errors, *pos, text.to_string());
        }

        // The char after the trailing quote.
        *pos += 1;
    } else {
        // A regular name: collect chars until the next white space or reserved char.
        while (*pos <= end_pos)
            && !is_white_space_char(at(*pos))
            && (at(*pos) != b'=')
            && (at(*pos) != b'<')
            && (at(*pos) != b'>')
            && (at(*pos) != b'/')
        {
            token.push(at(*pos));
            *pos += 1;
        }
    }

    to_string(&token)
}

/// True if the string is a valid element name.
// C++: the loop over the characters checks the first character again each time (`ch` is never
// updated), so only the first character counts.
fn is_valid_name(st: &str) -> bool {
    let st = st.as_bytes();
    let length = st.len();
    if length < 1 {
        return false;
    }

    // The start character.
    let ch = st[0];
    if !((ch == b':') || (ch == b'_') || ch.is_ascii_uppercase() || ch.is_ascii_lowercase()) {
        return false;
    }

    // The other characters (sic: ch).
    for _ in 0..length {
        if !((ch == b':')
            || (ch == b'_')
            || (ch == b'-')
            || (ch == b'.')
            || ch.is_ascii_digit()
            || ch.is_ascii_uppercase()
            || ch.is_ascii_lowercase())
        {
            return false;
        }
    }

    true
}

/// Space, carriage return, line feed or tab.
fn is_white_space_char(ch: u8) -> bool {
    (ch == b' ') || (ch == 0x09) || (ch == 0x0d) || (ch == 0x0a)
}

/// Reduces every run of white space between normal characters to one space, and removes the
/// white space at the beginning and the end.
fn condense_white_space(input: &[u8]) -> Vec<u8> {
    let mut normal_char_seen = false;
    let mut output = Vec::with_capacity(1024);

    for i in 0..input.len() {
        if !is_white_space_char(input[i]) {
            if i == 0 {
                output.push(input[i]);
            } else {
                // A single space before the text char.
                if is_white_space_char(input[i - 1]) && normal_char_seen {
                    output.push(b' ');
                }
                output.push(input[i]);
            }

            normal_char_seen = true;
        }
    }

    output
}

/// Turns the character positions of the errors into line and column numbers for the input.
fn decode_error_positions(input: &[u8], errors: &mut [XmlError]) {
    // The character positions where the lines start.
    let mut line_start_pos: Vec<i32> = Vec::with_capacity(1024);
    line_start_pos.push(0); // the first line starts at position 0

    let input_length = input.len() as i32;

    for i in 0..input_length {
        if input[i as usize] == b'\n' {
            if (i < input_length - 1) && (input[i as usize + 1] == b'\r') {
                line_start_pos.push(i + 2);
            } else {
                line_start_pos.push(i + 1);
            }
        }
    }

    let num_lines = line_start_pos.len() as i32;

    for e in errors.iter_mut() {
        let pos = e.line;

        // Find the line.
        let mut line = 0;
        while (line < num_lines) && (line_start_pos[line as usize] <= pos) {
            line += 1;
        }
        line -= 1; // back one line

        if line < 0 {
            line = 0;
        }
        if line >= num_lines {
            line = num_lines - 1;
        }

        // Lines and columns count from 1.
        e.line = line + 1;
        e.column = pos - line_start_pos[line as usize] + 1;
    }
}

/// C isspace() in the "C" locale.
fn is_c_space(c: u8) -> bool {
    c == b' ' || (0x09..=0x0d).contains(&c)
}

/// The part of the string before the first NUL (what std::stoi(s.c_str()) sees).
fn c_str(s: &str) -> &[u8] {
    let b = s.as_bytes();
    &b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]
}

/// std::stoi (strtol, base 10, then the int range check): None where it throws.
fn cpp_stoi(s: &str) -> Option<i32> {
    let b = c_str(s);
    let mut i = 0;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        negative = b[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut value: i128 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        if value < (1i128 << 64) {
            value = value * 10 + (b[i] - b'0') as i128;
        }
        i += 1;
    }
    if i == start {
        return None; // invalid_argument: no conversion
    }
    if negative {
        value = -value;
    }
    if value < i32::MIN as i128 || value > i32::MAX as i128 {
        return None; // out_of_range
    }
    Some(value as i32)
}

fn starts_with_ignore_case(b: &[u8], s: &str) -> bool {
    b.len() >= s.len() && b[..s.len()].eq_ignore_ascii_case(s.as_bytes())
}

/// Whether the decimal number digits * 10^exp10 (digits without leading or trailing zeros) is
/// exactly a multiple of 2^-1074, i.e. exactly representable as a subnormal double.
fn decimal_is_exact_subnormal(digits: &[u8], exp10: i64) -> bool {
    if exp10 >= 0 {
        return false; // an integer >= 1 is not subnormal
    }
    let n = (-exp10) as usize;
    // digits must be divisible by 5^n; 5^n has more than 0.69 * n digits.
    if (digits.len() as f64) < 0.69 * n as f64 {
        return false;
    }
    let mut q: Vec<u8> = digits.to_vec();
    let divide = |q: &mut Vec<u8>, d: u32| -> bool {
        let mut rem = 0u32;
        for x in q.iter_mut() {
            let cur = rem * 10 + *x as u32;
            *x = (cur / d) as u8;
            rem = cur % d;
        }
        while q.len() > 1 && q[0] == 0 {
            q.remove(0);
        }
        rem == 0
    };
    for _ in 0..n {
        if !divide(&mut q, 5) {
            return false;
        }
    }
    // The value is now q * 2^-n: a multiple of 2^-1074 if n <= 1074, or if 2^(n-1074) | q.
    if n > 1074 {
        for _ in 0..(n - 1074) {
            if !divide(&mut q, 2) {
                return false;
            }
        }
    }
    true
}

/// A hexadecimal float after "0x" as glibc's strtod reads it: Some((x, erange)), or None if
/// there is no hex digit (then strtod reads just the "0").
fn parse_hex_float(b: &[u8], negative: bool) -> Option<(f64, bool)> {
    let hex = |c: u8| (c as char).to_digit(16);
    let mut i = 0;
    let mut mant: u64 = 0;
    let mut sticky = false;
    let mut exp2: i64 = 0;
    let mut any = false;

    while i < b.len() {
        let Some(d) = hex(b[i]) else { break };
        any = true;
        if mant >> 60 == 0 {
            mant = mant * 16 + d as u64;
        } else {
            exp2 += 4;
            sticky |= d != 0;
        }
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        let mut j = i + 1;
        let mut frac_any = false;
        while j < b.len() {
            let Some(d) = hex(b[j]) else { break };
            frac_any = true;
            if mant >> 60 == 0 {
                mant = mant * 16 + d as u64;
                exp2 -= 4;
            } else {
                sticky |= d != 0;
            }
            j += 1;
        }
        if any || frac_any {
            i = j;
            any = true;
        }
    }
    if !any {
        return None;
    }
    // The binary exponent: 'p', an optional sign and at least one decimal digit.
    if i < b.len() && (b[i] == b'p' || b[i] == b'P') {
        let mut k = i + 1;
        let mut eneg = false;
        if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
            eneg = b[k] == b'-';
            k += 1;
        }
        if k < b.len() && b[k].is_ascii_digit() {
            let mut e: i64 = 0;
            while k < b.len() && b[k].is_ascii_digit() {
                if e < 100_000_000 {
                    e = e * 10 + (b[k] - b'0') as i64;
                }
                k += 1;
            }
            exp2 += if eneg { -e } else { e };
        }
    }

    let sign = if negative { -1.0 } else { 1.0 };
    if mant == 0 {
        return Some((sign * 0.0, false));
    }

    // value = mant * 2^exp2, in [2^e, 2^(e+1)).
    let msb = 63 - mant.leading_zeros() as i64;
    let mut e = msb + exp2;
    // Round to `bits` significant bits: 53, fewer for a subnormal.
    let round = |bits: i64| -> (u64, bool, bool) {
        // (kept bits, inexact, carried into the next binade)
        let shift = msb + 1 - bits;
        if shift <= 0 {
            return (mant << (-shift) as u32, sticky, false);
        }
        if shift > 64 {
            return (0, true, false);
        }
        let kept = if shift == 64 { 0 } else { mant >> shift };
        let half = (mant >> (shift - 1)) & 1 == 1;
        let rest = sticky || (shift >= 2 && mant & ((1u64 << (shift - 1)) - 1) != 0);
        let up = half && (rest || kept & 1 == 1);
        let kept2 = kept + up as u64;
        let carried = bits > 0 && kept2 == 1u64 << bits;
        (kept2, half || rest, carried)
    };

    if e >= -1022 {
        let (mut kept, _inexact, carried) = round(53);
        if carried {
            kept >>= 1;
            e += 1;
        }
        if e > 1023 {
            return Some((sign * f64::INFINITY, true)); // overflow: HUGE_VAL, ERANGE
        }
        let bits = ((e + 1023) as u64) << 52 | (kept & ((1u64 << 52) - 1));
        return Some((sign * f64::from_bits(bits), false));
    }

    // Subnormal: tiny unless rounding to 53 bits carries it to 2^-1022.
    let tiny = !(e == -1023 && round(53).2);
    let (kept, inexact, _) = round(e + 1075);
    // Underflow: the rounded value, and ERANGE.
    Some((sign * f64::from_bits(kept), tiny && inexact))
}

/// std::stod (glibc strtod, then the ERANGE check): None where it throws.
fn cpp_stod(s: &str) -> Option<f64> {
    match c_strtod(s) {
        Some((x, false)) => Some(x),
        _ => None,
    }
}

/// C atof() (glibc strtod without an error check): 0 where nothing converts, and what strtod
/// returns on ERANGE (HUGE_VAL, or the rounded tiny value).
pub fn c_atof(s: &str) -> f64 {
    match c_strtod(s) {
        Some((x, _)) => x,
        None => 0.0,
    }
}

/// glibc strtod: Some((value, ERANGE)), or None if nothing converts.
// Not modelled: the payload of "nan(...)", and the ERANGE of a value just below 2^-1022 that
// rounds up to it.
fn c_strtod(s: &str) -> Option<(f64, bool)> {
    let b = c_str(s);
    let mut i = 0;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let mut negative = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        negative = b[i] == b'-';
        i += 1;
    }
    let rest = &b[i..];
    let sign = if negative { -1.0 } else { 1.0 };

    if starts_with_ignore_case(rest, "inf") {
        return Some((sign * f64::INFINITY, false));
    }
    if starts_with_ignore_case(rest, "nan") {
        return Some((if negative { -f64::NAN } else { f64::NAN }, false));
    }
    if rest.len() >= 2 && rest[0] == b'0' && (rest[1] == b'x' || rest[1] == b'X') {
        if let Some(r) = parse_hex_float(&rest[2..], negative) {
            return Some(r);
        }
    }

    // A decimal number: digits, an optional '.' and digits (at least one digit), an optional
    // exponent with at least one digit.
    let mut j = 0;
    let mut digits = Vec::new();
    let mut exp10: i64 = 0;
    while j < rest.len() && rest[j].is_ascii_digit() {
        digits.push(rest[j] - b'0');
        j += 1;
    }
    if j < rest.len() && rest[j] == b'.' {
        j += 1;
        while j < rest.len() && rest[j].is_ascii_digit() {
            digits.push(rest[j] - b'0');
            exp10 -= 1;
            j += 1;
        }
    }
    if digits.is_empty() {
        return None; // invalid_argument: no conversion
    }
    if j < rest.len() && (rest[j] == b'e' || rest[j] == b'E') {
        let mut k = j + 1;
        let mut eneg = false;
        if k < rest.len() && (rest[k] == b'+' || rest[k] == b'-') {
            eneg = rest[k] == b'-';
            k += 1;
        }
        if k < rest.len() && rest[k].is_ascii_digit() {
            let mut e: i64 = 0;
            while k < rest.len() && rest[k].is_ascii_digit() {
                if e < 100_000_000 {
                    e = e * 10 + (rest[k] - b'0') as i64;
                }
                k += 1;
            }
            exp10 += if eneg { -e } else { e };
            j = k;
        }
    }

    // The correctly rounded value, as glibc's strtod gives it.
    let text = std::str::from_utf8(&rest[..j]).unwrap();
    let x: f64 = text.parse().unwrap();

    // ERANGE: overflow, or a tiny result that is not exact.
    let mut erange = x.is_infinite();
    let first = digits.iter().position(|&d| d != 0);
    if let Some(first) = first {
        if x == 0.0 {
            erange = true;
        } else if x < f64::MIN_POSITIVE {
            let last = digits.iter().rposition(|&d| d != 0).unwrap();
            let sig = &digits[first..=last];
            let e = exp10 + (digits.len() - 1 - last) as i64;
            if !decimal_is_exact_subnormal(sig, e) {
                erange = true;
            }
        }
    }

    Some((sign * x, erange))
}

impl XmlNode {
    /// A node of the given type (XmlNode(NodeType t, XmlNode *parent)).
    pub fn new(t: NodeType) -> Self {
        XmlNode {
            node_type: t,
            name: String::new(),
            child: Vec::new(),
            child_element: Vec::new(),
            attribute: Vec::new(),
            text: String::new(),
        }
    }

    /// The number of child elements with the given name.
    pub fn num_child_elements(&self, name: &str) -> i32 {
        self.child_element.iter().filter(|c| c.name == name).count() as i32
    }

    /// The child element with the given name and index (0 for the first), or None.
    pub fn get_child_element(&self, name: &str, index: i32) -> Option<&XmlNode> {
        let mut counter = 0;
        for c in self.child_element.iter() {
            if c.name == name {
                if index == counter {
                    return Some(c);
                }
                counter += 1;
            }
        }
        None
    }

    /// True if this node has an attribute with the given name.
    pub fn has_attribute(&self, name: &str) -> bool {
        self.attribute.iter().any(|a| a.name == name)
    }

    fn find_attribute(&self, name: &str) -> Option<&XmlAttribute> {
        self.attribute.iter().find(|a| a.name == name)
    }

    /// The integer value of the given attribute (std::stoi); AttributeNotFound if it does not
    /// exist, BadAttribute if its value does not convert.
    pub fn get_attribute_int(&self, name: &str) -> Result<i32, XmlException> {
        match self.find_attribute(name) {
            Some(a) => cpp_stoi(&a.value).ok_or(XmlException::BadAttribute),
            None => Err(XmlException::AttributeNotFound(name.to_string())),
        }
    }

    /// The double value of the given attribute (std::stod); AttributeNotFound if it does not
    /// exist, BadAttribute if its value does not convert.
    pub fn get_attribute_double(&self, name: &str) -> Result<f64, XmlException> {
        match self.find_attribute(name) {
            Some(a) => cpp_stod(&a.value).ok_or(XmlException::BadAttribute),
            None => Err(XmlException::AttributeNotFound(name.to_string())),
        }
    }

    /// The string value of the given attribute; AttributeNotFound if it does not exist.
    pub fn get_attribute_string(&self, name: &str) -> Result<String, XmlException> {
        match self.find_attribute(name) {
            Some(a) => Ok(a.value.clone()),
            None => Err(XmlException::AttributeNotFound(name.to_string())),
        }
    }

    /// The XML text of this element and all of its children.
    pub fn to_xml_string(&self) -> String {
        let mut os = String::new();
        self.to_xml_string_into(&mut os, 0);
        os
    }

    fn to_xml_string_into(&self, os: &mut String, indent: usize) {
        let pad = " ".repeat(indent);
        match self.node_type {
            NodeType::Element => {
                // The start tag of the element.
                os.push_str(&pad);
                os.push('<');
                os.push_str(&self.name);

                for a in self.attribute.iter() {
                    // C++: sprintf(st, " %s=\"%s\"", ...) into char st[1024] (%s stops at a NUL).
                    let cut = |s: &str| s.split('\0').next().unwrap().to_string();
                    os.push_str(&format!(" {}=\"{}\"", cut(&a.name), cut(&a.value)));
                }

                // Without children and content text, close the element and return.
                if self.child.is_empty() && self.text.is_empty() {
                    os.push_str("/>\n");
                    return;
                } else {
                    os.push_str(">\n");
                }

                // The child elements and the text content.
                for c in self.child.iter() {
                    c.to_xml_string_into(os, indent + 2);
                }

                // The end tag of the element.
                os.push_str(&pad);
                os.push_str("</");
                os.push_str(&self.name);
                os.push_str(">\n");
            }
            NodeType::Text | NodeType::Other => {
                // A text section, or another leaf node (comment, CDATA, etc.).
                os.push_str(&pad);
                os.push_str(&self.text);
                os.push('\n');
            }
        }
    }
}

// ----------------------------------------------------------------------------
// XmlHelper: static support functions for the parser.
// ----------------------------------------------------------------------------

pub struct XmlHelper;

impl XmlHelper {
    /// The child element with the given name and index; the C++ throws a std::string if it
    /// does not exist.
    pub fn get_child_node<'a>(node: &'a XmlNode, child_name: &str, index: i32) -> Result<&'a XmlNode, String> {
        match node.get_child_element(child_name, index) {
            Some(c) => Ok(c),
            None => Err(format!(
                "The child element <{}> of the node <{}> at position {} does not exist!",
                child_name, node.name, index
            )),
        }
    }

    fn missing(node: &XmlNode, attr_name: &str) -> XmlFailure {
        XmlFailure::Message(format!("The attribute '{}' for the element <{}> does not exist!", attr_name, node.name))
    }

    /// readAttribute(node, attrName, double &attrValue).
    pub fn read_attribute_double(node: &XmlNode, attr_name: &str) -> Result<f64, XmlFailure> {
        if !node.has_attribute(attr_name) {
            return Err(Self::missing(node, attr_name));
        }
        node.get_attribute_double(attr_name).map_err(XmlFailure::Exception)
    }

    /// readAttribute(node, attrName, int &attrValue).
    pub fn read_attribute_int(node: &XmlNode, attr_name: &str) -> Result<i32, XmlFailure> {
        if !node.has_attribute(attr_name) {
            return Err(Self::missing(node, attr_name));
        }
        node.get_attribute_int(attr_name).map_err(XmlFailure::Exception)
    }

    /// readAttribute(node, attrName, std::string &attrValue).
    pub fn read_attribute_string(node: &XmlNode, attr_name: &str) -> Result<String, XmlFailure> {
        if !node.has_attribute(attr_name) {
            return Err(Self::missing(node, attr_name));
        }
        node.get_attribute_string(attr_name).map_err(XmlFailure::Exception)
    }

    /// A very basic XML formatter: only does indentation and requires closing tags to be on
    /// their own line. Err is the what() of the std::out_of_range the C++ throws for a line
    /// shorter than two characters at indentation 0.
    // C++: a closing tag at indentation 0 makes the unsigned indentation wrap to 4294967294 and
    // allocates that many spaces; here that is an Err.
    pub fn format_xml_string(unformatted_string: &str) -> Result<String, String> {
        // Get rid of the current indentation: regex_replace(s, "\n\s+", "\n").
        let b = unformatted_string.as_bytes();
        let is_space = |c: u8| c == b' ' || (0x09..=0x0d).contains(&c);
        let mut s: Vec<u8> = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'\n' && i + 1 < b.len() && is_space(b[i + 1]) {
                i += 1;
                while i < b.len() && is_space(b[i]) {
                    i += 1;
                }
                s.push(b'\n');
            } else {
                s.push(b[i]);
                i += 1;
            }
        }

        // Split into lines (std::getline).
        let mut lines: Vec<&[u8]> = s.split(|&c| c == b'\n').collect();
        if lines.last().is_some_and(|l| l.is_empty()) {
            lines.pop();
        }

        // Indent properly.
        let mut indent: u32 = 0;
        let mut os: Vec<u8> = Vec::new();
        for line in lines {
            // A closing tag reduces the indentation by one step.
            if line.starts_with(b"</") {
                indent = indent.wrapping_sub(2);
                if indent > u32::MAX / 2 {
                    return Err("std::string(4294967294, ' '): indentation below zero".to_string());
                }
            }
            let mut l: Vec<u8> = vec![b' '; indent as usize];
            l.extend_from_slice(line);

            os.extend_from_slice(&l);
            os.push(b'\n');

            // Unless the line is a self-closing or closing tag, increase the indentation.
            if l.len() < 2 {
                return Err(format!(
                    "basic_string::substr: __pos (which is {}) > this->size() (which is {})",
                    (l.len() as u64).wrapping_sub(2),
                    l.len()
                ));
            }
            let start = indent as usize;
            let head = &l[start..(start + 2).min(l.len())];
            if &l[l.len() - 2..] != b"/>" && head != b"</" {
                indent += 2;
            }
        }

        Ok(String::from_utf8(os).expect("cut inside a UTF-8 sequence"))
    }
}
