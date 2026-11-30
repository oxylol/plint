// Port of SegmentSequence.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

//! A sequence of phonetic segments (a .seg file), each a list of key-value labels.
//!
//! Files are read as bytes; bytes that are not UTF-8 become U+FFFD, as in `xml.rs` (VocalTractLab's
//! files are ASCII).

use crate::xml::c_atof;

/// printf("%.<prec>f", x) as glibc writes it. Rust's fixed-point formatting rounds as glibc's does
/// (the exact binary value, ties to even) and prints infinities and -0 the same; NaN is "nan" or
/// "-nan" as glibc writes it.
pub(crate) fn printf_fixed(x: f64, precision: usize) -> String {
    if x.is_nan() {
        (if x.is_sign_negative() { "-nan" } else { "nan" }).to_string()
    } else {
        format!("{:.*}", precision, x)
    }
}

/// printf("%f", x), which is also what std::to_string(double) gives.
pub(crate) fn printf_f(x: f64) -> String {
    printf_fixed(x, 6)
}

/// The part of the string before the first NUL (what string(char *) keeps).
fn until_nul(s: &str) -> &str {
    match s.find('\0') {
        Some(k) => &s[..k],
        None => s,
    }
}

// ****************************************************************************
/// This class represents a list of key-value pairs (labels) for a phonetic segment.
// ****************************************************************************

#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub duration_s: f64,
    /// MAX_LABELS keys.
    pub key: Vec<String>,
    /// MAX_LABELS values.
    pub value: Vec<String>,
}

/// The fixed keys; the other MAX_LABELS - 14 entries of fixedKey[] are empty.
const FIXED_KEYS: [&str; 14] = [
    // Phone-level parameters
    "name",
    "duration_s",
    // Syllable-level parameters
    "start_of_syllable",
    "word_accent",
    "phrase_accent",
    "pitch_target_offset_st",
    "pitch_target_slope_st_s",
    // Word-level parameters
    "start_of_word",
    "word_orthographic",
    "word_canonic",
    "part_of_speech",
    // Intonation-phrase-level parameters
    "start_of_phrase",
    // Sentence-level parameters
    "start_of_sentence",
    "sentence_type",
];

impl Default for Segment {
    fn default() -> Self {
        Segment::new()
    }
}

impl Segment {
    pub const NAME_INDEX: usize = 0;
    pub const DURATION_INDEX: usize = 1;
    pub const MAX_LABELS: usize = 256;

    /// Segment::fixedKey[i].
    pub fn fixed_key(i: usize) -> &'static str {
        if i < FIXED_KEYS.len() {
            FIXED_KEYS[i]
        } else {
            ""
        }
    }

    pub fn new() -> Self {
        let mut s = Segment {
            duration_s: 0.0,
            key: vec![String::new(); Segment::MAX_LABELS],
            value: vec![String::new(); Segment::MAX_LABELS],
        };
        s.reset();
        s
    }

    /// Resets the segment labels.
    pub fn reset(&mut self) {
        for i in 0..Segment::MAX_LABELS {
            self.key[i].clear();
            self.key[i].push_str(Segment::fixed_key(i));
            self.value[i].clear();
        }
        self.duration_s = 0.0;
    }

    /// The value for the given key, or an empty string if the key does not exist.
    pub fn get_value(&self, key_name: &str) -> &str {
        match self.key.iter().position(|k| k == key_name) {
            Some(k) => &self.value[k],
            None => "",
        }
    }

    /// Sets the given value for the given key. If the key does not exist, false is returned, and
    /// otherwise true.
    pub fn set_value(&mut self, key_name: &str, value_name: &str) -> bool {
        match self.key.iter().position(|k| k == key_name) {
            Some(k) => {
                self.value[k] = value_name.to_string();
                true
            }
            None => {
                println!("Segment::setValue(): The key {} does not exist!", key_name);
                false
            }
        }
    }

    /// Parses the given text line with respect to the key-value pairs. The syntax of the line
    /// should be: key1 = value1; key2 = value2; ...
    /// If no (key, value) pairs were read, false is returned.
    pub fn parse(&mut self, line: &str) -> bool {
        let b = line.as_bytes();
        let length = b.len();
        let mut pos = 0;
        let mut num_pairs_read = 0;

        // Clear the current segment data.
        self.reset();

        // Retrieve one key-value pair in each loop. Keys and values end at ASCII bytes, so
        // the slices are on character boundaries.
        while pos < length {
            // Skip all white spaces.
            while (pos < length) && ((b[pos] == b' ') || (b[pos] == b'\t')) {
                pos += 1;
            }

            // Read the key (up to the next "=" sign).
            let key_start = pos;
            while (pos < length) && (b[pos] != b'=') {
                pos += 1;
            }
            let mut read_key = &line[key_start..pos];

            // Go to the next char after the "=".
            pos += 1;

            // Skip all white spaces.
            while (pos < length) && ((b[pos] == b' ') || (b[pos] == b'\t')) {
                pos += 1;
            }

            // Read the value (up to the next semicolon or the end of the line).
            let value_start = pos.min(length);
            while (pos < length) && (b[pos] != b';') {
                pos += 1;
            }
            let mut read_value = &line[value_start..pos.min(length)];

            // Go to the next char after the ";".
            pos += 1;

            // Remove all white spaces at the end of the key and the value string.
            while read_key.ends_with(' ') {
                read_key = &read_key[..read_key.len() - 1];
            }
            while read_value.ends_with(' ') {
                read_value = &read_value[..read_value.len() - 1];
            }

            // Put the key-value pair in the list.
            if !read_key.is_empty() && !read_value.is_empty() {
                // Is the key one of the fixed keys?
                let mut k: i32 = -1;
                let mut free_label_index: i32 = -1;
                let mut i = 0;
                while (i < Segment::MAX_LABELS) && (k == -1) {
                    if !Segment::fixed_key(i).is_empty() && (Segment::fixed_key(i) == read_key) {
                        k = i as i32;
                    }
                    if self.key[i].is_empty() && (free_label_index == -1) {
                        free_label_index = i as i32;
                    }
                    i += 1;
                }

                if k != -1 {
                    let k = k as usize;
                    self.key[k] = Segment::fixed_key(k).to_string();
                    self.value[k] = read_value.to_string();
                } else if free_label_index != -1 {
                    let f = free_label_index as usize;
                    self.key[f] = read_key.to_string();
                    self.value[f] = read_value.to_string();
                }

                num_pairs_read += 1;
            }
        }

        // Transform the duration string to double.
        self.duration_s = c_atof(&self.value[Segment::DURATION_INDEX]);

        num_pairs_read > 0
    }

    /// Puts all key-value pairs into one line of text (and the duration, as "%f", into its value).
    pub fn get_text_line(&mut self) -> String {
        self.value[Segment::DURATION_INDEX] = printf_f(self.duration_s);

        let mut line = String::new();
        for i in 0..Segment::MAX_LABELS {
            if (!self.key[i].is_empty() && !self.value[i].is_empty()) || (self.key[i] == "name") {
                line.push_str(&self.key[i]);
                line.push_str(" = ");
                line.push_str(&self.value[i]);
                line.push_str("; ");
            }
        }
        line
    }

    /// Checks the plausibility of the key and value strings and returns an error string, or an
    /// empty string when there is no error.
    pub fn check(&self) -> String {
        // None of the strings may contain "=" or ";".
        for i in 0..Segment::MAX_LABELS {
            if self.key[i].contains('=') {
                return format!("Error: The key {} contains the character '=' !", self.key[i]);
            }
            if self.key[i].contains(';') {
                return format!("Error: The key {} contains the character ';' !", self.key[i]);
            }
            if self.value[i].contains('=') {
                return format!("Error: The value {} contains the character '=' !", self.value[i]);
            }
            if self.value[i].contains(';') {
                return format!("Error: The value {} contains the character ';' !", self.value[i]);
            }
        }

        // The duration should not be smaller than 1 ms.
        if self.duration_s < 0.001 {
            return "Warning: The duration is shorter than 1 ms!".to_string();
        }

        String::new()
    }
}

// ****************************************************************************
/// A sequence of phonetic segments with several key-value pairs (labels) per segment. This
/// allows the segmentation and labeling of acoustic data.
// ****************************************************************************

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SegmentSequence {
    segment: Vec<Segment>,
    /// Index of the next considered segment for the iteration of units.
    next_segment: i32,
    // C++: not initialised before the first resetIteration(); here 0.
    next_segment_start_time_s: f64,
}

impl SegmentSequence {
    pub fn new() -> Self {
        let mut s = SegmentSequence::default();
        s.clear();
        s
    }

    pub fn clear(&mut self) {
        self.segment.clear();
        self.next_segment = 0;
    }

    /// The number of segments.
    pub fn num_segments(&self) -> i32 {
        self.segment.len() as i32
    }

    /// The segment with the given index, or None if the index is out of range.
    pub fn get_segment(&self, index: i32) -> Option<&Segment> {
        if self.is_valid_index(index) {
            Some(&self.segment[index as usize])
        } else {
            None
        }
    }

    pub fn get_segment_mut(&mut self, index: i32) -> Option<&mut Segment> {
        if self.is_valid_index(index) {
            Some(&mut self.segment[index as usize])
        } else {
            None
        }
    }

    /// True if the given index specifies an existing segment.
    pub fn is_valid_index(&self, index: i32) -> bool {
        (index >= 0) && (index < self.segment.len() as i32)
    }

    /// The start time of the given segment (0 for an invalid index).
    pub fn get_segment_begin_s(&self, index: i32) -> f64 {
        let mut t_s = 0.0;
        if self.is_valid_index(index) {
            for i in 0..index as usize {
                t_s += self.segment[i].duration_s;
            }
        }
        t_s
    }

    /// The end time of the given segment (0 for an invalid index).
    pub fn get_segment_end_s(&self, index: i32) -> f64 {
        let mut t_s = 0.0;
        if self.is_valid_index(index) {
            for i in 0..=index as usize {
                t_s += self.segment[i].duration_s;
            }
        }
        t_s
    }

    /// The index of the segment at the position pos_s, or -1 if there is none.
    pub fn get_index_at(&self, pos_s: f64) -> i32 {
        let mut k = -1;
        let mut start_s = 0.0;
        let mut i = 0;
        while (i < self.segment.len()) && (k == -1) {
            if (pos_s >= start_s) && (pos_s < start_s + self.segment[i].duration_s) {
                k = i as i32;
            }
            start_s += self.segment[i].duration_s;
            i += 1;
        }
        k
    }

    /// The duration of this sequence.
    pub fn get_duration_s(&self) -> f64 {
        let mut duration_s = 0.0;
        for s in &self.segment {
            duration_s += s.duration_s;
        }
        duration_s
    }

    /// Adds (a copy of) the given segment to the end of the sequence.
    pub fn append_segment(&mut self, s: &Segment) {
        self.segment.push(s.clone());
    }

    /// appendSegment(string name, double duration_s): adds a segment with the given name and
    /// duration to the end of the sequence.
    pub fn append_named_segment(&mut self, name: &str, duration_s: f64) {
        let mut s = Segment::new();
        s.value[Segment::NAME_INDEX] = name.to_string();
        s.duration_s = duration_s;
        s.value[Segment::DURATION_INDEX] = printf_f(duration_s); // std::to_string
        self.segment.push(s);
    }

    /// Inserts (a copy of) the segment at the position index (which must be that of an existing
    /// segment).
    pub fn insert_segment(&mut self, s: &Segment, index: i32) {
        if !self.is_valid_index(index) {
            return;
        }
        self.segment.insert(index as usize, s.clone());
    }

    /// Deletes the segment at the position index.
    pub fn delete_segment(&mut self, index: i32) {
        if !self.is_valid_index(index) {
            return;
        }
        self.segment.remove(index as usize);
    }

    /// Makes sure that every segment has the provided minimum duration. The total duration
    /// increments that are used to give short segments the minimum duration are subtracted from
    /// longer segments, proportional to their duration, so the total duration of the utterance
    /// should not change.
    pub fn set_min_segment_duration(&mut self, min_duration_s: f64) {
        const DELTA_DURATION_S: f64 = 0.005; // 5 ms
        let mut total_increment_s = 0.0;
        let mut total_duration_of_long_segments = 0.0;

        // Ensure the minimum duration for all segments and sum up the durations of the *long*
        // segments.
        for s in self.segment.iter_mut() {
            // Pause segments and glottal stops are not processed.
            let name = &s.value[Segment::NAME_INDEX];
            if name.is_empty() || name == "?" {
                continue;
            }

            if s.duration_s < min_duration_s {
                let increment_s = min_duration_s - s.duration_s;
                total_increment_s += increment_s;
                s.duration_s = min_duration_s;
            } else if s.duration_s >= min_duration_s + DELTA_DURATION_S {
                total_duration_of_long_segments += s.duration_s;
            }
        }

        // Reduce the length of the *long* segments so that the total duration of the utterance
        // is the same as before.

        // Safety check.
        if total_duration_of_long_segments < 0.001 {
            total_duration_of_long_segments = 0.001; // 1 ms
        }

        for s in self.segment.iter_mut() {
            let name = &s.value[Segment::NAME_INDEX];
            if name.is_empty() || name == "?" {
                continue;
            }

            if s.duration_s >= min_duration_s + DELTA_DURATION_S {
                let decrement_s = total_increment_s * (s.duration_s / total_duration_of_long_segments);
                s.duration_s -= decrement_s;

                // Also the shortened *long* segments may not become shorter than the minimum.
                if s.duration_s < min_duration_s {
                    s.duration_s = min_duration_s;
                }
            }
        }
    }

    /// Writes a text file with the segment sequence (one getTextLine() per line, which also
    /// writes each duration, as "%f", into its value).
    pub fn write_to_file(&mut self, file_name: &str) -> bool {
        let Ok(mut f) = std::fs::File::create(file_name) else {
            return false;
        };
        let mut text = String::new();
        for s in self.segment.iter_mut() {
            text.push_str(&s.get_text_line());
            text.push('\n');
        }
        use std::io::Write;
        let _ = f.write_all(text.as_bytes());
        true
    }

    /// Reads a text file with the segment sequence: each line that has a key-value pair is a
    /// segment.
    pub fn read_from_file(&mut self, file_name: &str) -> bool {
        let Ok(bytes) = std::fs::read(file_name) else {
            return false;
        };
        let text = String::from_utf8_lossy(&bytes);

        // file.getline(st, 2047) until eof: each line, and the piece after the last "\n"; a line
        // of more than 2046 bytes is cut there and sets the failbit.
        let mut s = Segment::new();
        self.segment.clear();
        for piece in text.split('\n') {
            let b = piece.as_bytes();
            let (line, too_long) = if b.len() > 2046 {
                let mut k = 2046;
                while !piece.is_char_boundary(k) {
                    k -= 1;
                }
                (&piece[..k], true)
            } else {
                (piece, false)
            };
            if s.parse(until_nul(line)) {
                self.segment.push(s.clone());
            }
            // C++: after a line that is too long, getline() fails without ever reaching eof,
            // and the loop never ends. Here the reading stops.
            if too_long {
                break;
            }
        }
        true
    }

    /// Imports a phoneme sequence from the ESPS/waves+ file format, that was used in the Berlin
    /// Emotion database by Sendlmeier.
    pub fn import_from_esps(&mut self, file_name: &str) -> bool {
        let Ok(bytes) = std::fs::read(file_name) else {
            println!("Cannot open file {}.", file_name);
            return false;
        };
        let text = String::from_utf8_lossy(&bytes);

        // Clear the current segments.
        self.segment.clear();

        #[derive(PartialEq)]
        enum State {
            WaitForBeginning,
            ReadPhones,
        }
        const MAX_TOKENS: usize = 5;
        // A token keeps its last value when `is >> token` finds nothing.
        let mut token: [String; MAX_TOKENS] = Default::default();
        let mut s = Segment::new();
        let mut last_name = "-".to_string();
        let mut last_pos_s = 0.0;
        let mut state = State::WaitForBeginning;

        // while (file) { file.getline(line, 1023); ... }: each line, and once more an empty one
        // (the getline() that fails at the end); a line of more than 1022 bytes is cut there and
        // ends the loop.
        let mut pieces: Vec<&str> = text.split('\n').collect();
        if pieces.last() == Some(&"") {
            pieces.pop();
        }
        pieces.push("");
        for piece in pieces {
            let (line, too_long) = if piece.len() > 1022 {
                let mut k = 1022;
                while !piece.is_char_boundary(k) {
                    k -= 1;
                }
                (&piece[..k], true)
            } else {
                (piece, false)
            };
            let mut words = until_nul(line).split(|c: char| c.is_ascii_whitespace() || c == '\x0b').filter(|w| !w.is_empty());
            let mut read = |t: &mut String| {
                if let Some(w) = words.next() {
                    *t = w.to_string();
                }
            };

            read(&mut token[0]);

            if state == State::WaitForBeginning {
                if token[0] == "#" {
                    state = State::ReadPhones;
                }
            } else {
                read(&mut token[1]);
                read(&mut token[2]); // Phone name
                read(&mut token[3]);

                if !token[2].is_empty() && !token[2].starts_with('+') && !token[2].starts_with('-') {
                    let pos_s = c_atof(&token[0]);

                    s.reset();
                    s.value[Segment::NAME_INDEX] = last_name.clone();
                    s.duration_s = pos_s - last_pos_s;
                    self.segment.push(s.clone());

                    last_pos_s = pos_s;
                    last_name = token[2].clone();
                }
            }
            if too_long {
                break;
            }
        }
        true
    }

    /// Resets the iteration of phones, syllables, words, or phrases.
    pub fn reset_iteration(&mut self) {
        self.next_segment = 0;
        self.next_segment_start_time_s = 0.0;
    }

    /// The next phone in the sequence with its start and end time, or None (and 0, 0) if there
    /// is no next phone. To initiate the iteration, call reset_iteration().
    pub fn get_next_phone(&mut self) -> (Option<&Segment>, f64, f64) {
        if (self.next_segment >= 0) && (self.next_segment < self.segment.len() as i32) {
            let k = self.next_segment as usize;
            let start_time_s = self.next_segment_start_time_s;
            let end_time_s = start_time_s + self.segment[k].duration_s;

            self.next_segment_start_time_s += self.segment[k].duration_s;
            self.next_segment += 1;
            (Some(&self.segment[k]), start_time_s, end_time_s)
        } else {
            (None, 0.0, 0.0)
        }
    }

    /// The next unit that starts where the key is "1" (syllable, word, phrase).
    fn get_next_unit(&mut self, key: &str) -> (Option<&Segment>, f64, f64) {
        let num_segments = self.segment.len() as i32;
        let starts = |seq: &SegmentSequence, k: i32| seq.segment[k as usize].get_value(key) == "1";

        // Iterate to the next segment where the key is 1.
        while (self.next_segment < num_segments) && !starts(self, self.next_segment) {
            self.next_segment_start_time_s += self.segment[self.next_segment as usize].duration_s;
            self.next_segment += 1;
        }

        // Found the beginning of a next unit?
        if (self.next_segment < num_segments) && starts(self, self.next_segment) {
            let k = self.next_segment as usize;
            let start_time_s = self.next_segment_start_time_s;

            // Go one segment further.
            self.next_segment_start_time_s += self.segment[k].duration_s;
            self.next_segment += 1;

            // Iterate to the next segment where the key is 1 or to the end of the sequence.
            while (self.next_segment < num_segments) && !starts(self, self.next_segment) {
                self.next_segment_start_time_s += self.segment[self.next_segment as usize].duration_s;
                self.next_segment += 1;
            }

            let end_time_s = self.next_segment_start_time_s;
            (Some(&self.segment[k]), start_time_s, end_time_s)
        } else {
            (None, 0.0, 0.0)
        }
    }

    /// The next syllable in terms of its first segment, start time and end time, or None.
    pub fn get_next_syllable(&mut self) -> (Option<&Segment>, f64, f64) {
        self.get_next_unit("start_of_syllable")
    }

    /// The next word in terms of its first segment, start time and end time, or None.
    pub fn get_next_word(&mut self) -> (Option<&Segment>, f64, f64) {
        self.get_next_unit("start_of_word")
    }

    /// The next phrase in terms of its first segment, start time and end time, or None.
    pub fn get_next_phrase(&mut self) -> (Option<&Segment>, f64, f64) {
        self.get_next_unit("start_of_phrase")
    }
}
