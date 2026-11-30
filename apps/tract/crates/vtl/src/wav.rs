// Port of AudioFile.h from VocalTractLab (the 'AudioFile' library by Adam Stark, 2017, GPL-3),
// as shipped with VocalTractLab (Peter Birkholz, GPL-3).
//
// AudioFile<T> is a template; VocalTractLab uses AudioFile<double>. Here T is f64 or f32 (the
// trait `Sample`), with the arithmetic of each expression in the type the C++ uses.
// Where the C++ reads past the end of a short or truncated file (undefined behaviour), this
// port panics on the index or, for the header and the chunk search, treats it as not found.

use std::fmt::Debug;
use std::ops::{Div, Mul};

/// The different types of audio file, plus types for a failure to load a file, or that none has
/// been loaded yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFileFormat {
    Error,
    NotLoaded,
    Wave,
    Aiff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endianness {
    LittleEndian,
    BigEndian,
}

/// The sample type T of AudioFile<T>: double or float.
pub trait Sample: Copy + PartialOrd + Default + Debug + Mul<Output = Self> + Div<Output = Self> {
    /// (T)x for a double x.
    fn from_f64(x: f64) -> Self;
    /// (T)i for an int i.
    fn from_i32(i: i32) -> Self;
    /// The value promoted to double, as in `sample * 32767.`.
    fn to_f64(self) -> f64;
    /// (int32_t)x as the x86-64 build computes it: INT_MIN outside the int range and for NaN.
    fn to_i32_trunc(self) -> i32;
}

/// `(int32_t)x` for a double x as x86-64 computes it (cvttsd2si): a value outside the int range,
/// or NaN, gives INT_MIN, where Rust's `as i32` would saturate.
fn cpp_int(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

impl Sample for f64 {
    fn from_f64(x: f64) -> Self {
        x
    }
    fn from_i32(i: i32) -> Self {
        i as f64
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn to_i32_trunc(self) -> i32 {
        cpp_int(self)
    }
}

impl Sample for f32 {
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn from_i32(i: i32) -> Self {
        i as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn to_i32_trunc(self) -> i32 {
        cpp_int(self as f64)
    }
}

/// Pre-defined 10-byte representations of common sample rates (80-bit IEEE extended).
const AIFF_SAMPLE_RATE_TABLE: [(u32, [u8; 10]); 19] = [
    (8000, [64, 11, 250, 0, 0, 0, 0, 0, 0, 0]),
    (11025, [64, 12, 172, 68, 0, 0, 0, 0, 0, 0]),
    (16000, [64, 12, 250, 0, 0, 0, 0, 0, 0, 0]),
    (22050, [64, 13, 172, 68, 0, 0, 0, 0, 0, 0]),
    (32000, [64, 13, 250, 0, 0, 0, 0, 0, 0, 0]),
    (37800, [64, 14, 147, 168, 0, 0, 0, 0, 0, 0]),
    (44056, [64, 14, 172, 24, 0, 0, 0, 0, 0, 0]),
    (44100, [64, 14, 172, 68, 0, 0, 0, 0, 0, 0]),
    (47250, [64, 14, 184, 146, 0, 0, 0, 0, 0, 0]),
    (48000, [64, 14, 187, 128, 0, 0, 0, 0, 0, 0]),
    (50000, [64, 14, 195, 80, 0, 0, 0, 0, 0, 0]),
    (50400, [64, 14, 196, 224, 0, 0, 0, 0, 0, 0]),
    (88200, [64, 15, 172, 68, 0, 0, 0, 0, 0, 0]),
    (96000, [64, 15, 187, 128, 0, 0, 0, 0, 0, 0]),
    (176400, [64, 16, 172, 68, 0, 0, 0, 0, 0, 0]),
    (192000, [64, 16, 187, 128, 0, 0, 0, 0, 0, 0]),
    (352800, [64, 17, 172, 68, 0, 0, 0, 0, 0, 0]),
    (2822400, [64, 20, 172, 68, 0, 0, 0, 0, 0, 0]),
    (5644800, [64, 21, 172, 68, 0, 0, 0, 0, 0, 0]),
];

/// A double as `std::cout << x` writes it (the default %g with precision 6).
pub fn format_g6(x: f64) -> String {
    const P: i32 = 6;
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let e = format!("{:.*e}", (P - 1) as usize, x);
    let (mantissa, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= P {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(mantissa), sign, exp.abs())
    } else {
        strip(&format!("{:.*}", (P - 1 - exp) as usize, x))
    }
}

#[derive(Clone, Debug)]
pub struct AudioFile<T: Sample> {
    /// The audio samples, by channel and then by sample index: samples[channel][sampleIndex].
    pub samples: Vec<Vec<T>>,

    audio_file_format: AudioFileFormat,
    sample_rate: u32,
    bit_depth: i32,
}

impl<T: Sample> Default for AudioFile<T> {
    fn default() -> Self {
        AudioFile::new()
    }
}

impl<T: Sample> AudioFile<T> {
    pub fn new() -> Self {
        AudioFile { samples: vec![Vec::new()], audio_file_format: AudioFileFormat::NotLoaded, sample_rate: 44100, bit_depth: 16 }
    }

    pub fn get_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn get_num_channels(&self) -> i32 {
        self.samples.len() as i32
    }

    pub fn is_mono(&self) -> bool {
        self.get_num_channels() == 1
    }

    pub fn is_stereo(&self) -> bool {
        self.get_num_channels() == 2
    }

    pub fn get_bit_depth(&self) -> i32 {
        self.bit_depth
    }

    pub fn get_num_samples_per_channel(&self) -> i32 {
        if !self.samples.is_empty() {
            self.samples[0].len() as i32
        } else {
            0
        }
    }

    /// The length in seconds from the number of samples and the sample rate.
    pub fn get_length_in_seconds(&self) -> f64 {
        self.get_num_samples_per_channel() as f64 / self.sample_rate as f64
    }

    /// What print_summary() prints.
    pub fn summary_text(&self) -> String {
        format!(
            "|======================================|\nNum Channels: {}\nNum Samples Per Channel: {}\nSample Rate: {}\nBit Depth: {}\nLength in Seconds: {}\n|======================================|\n",
            self.get_num_channels(),
            self.get_num_samples_per_channel(),
            self.sample_rate,
            self.bit_depth,
            format_g6(self.get_length_in_seconds())
        )
    }

    /// Prints a summary of the audio file to the console.
    pub fn print_summary(&self) {
        print!("{}", self.summary_text());
    }

    /// Sets the audio buffer by copying samples from another buffer; false if it has no channels.
    pub fn set_audio_buffer(&mut self, new_buffer: &[Vec<T>]) -> bool {
        let num_channels = new_buffer.len() as i32;

        if num_channels <= 0 {
            // C++: assert(false && "The buffer your are trying to use has no channels"), then
            // return false (the release build).
            return false;
        }

        let num_samples = new_buffer[0].len();

        self.samples.resize(new_buffer.len(), Vec::new());

        for k in 0..self.get_num_channels() as usize {
            // C++: assert(newBuffer[k].size() == numSamples); a shorter channel is read past its
            // end (here: a panic).
            self.samples[k].resize(num_samples, T::default());

            for i in 0..num_samples {
                self.samples[k][i] = new_buffer[k][i];
            }
        }

        true
    }

    /// Sets the buffer to a number of channels and samples per channel, keeping the existing
    /// audio and adding zeros to new channels or samples.
    pub fn set_audio_buffer_size(&mut self, num_channels: i32, num_samples: i32) {
        self.samples.resize(num_channels as usize, Vec::new());
        self.set_num_samples_per_channel(num_samples);
    }

    /// Sets the number of samples per channel, keeping the existing audio and adding zeros.
    pub fn set_num_samples_per_channel(&mut self, num_samples: i32) {
        let original_size = self.get_num_samples_per_channel();

        for i in 0..self.get_num_channels() as usize {
            self.samples[i].resize(num_samples as usize, T::default());

            // Set any new samples to zero (measured from the length of channel 0).
            if num_samples > original_size {
                for s in self.samples[i][original_size as usize..].iter_mut() {
                    *s = T::from_f64(0.0);
                }
            }
        }
    }

    /// Sets the number of channels. New channels have the right number of samples, all zero.
    pub fn set_num_channels(&mut self, num_channels: i32) {
        let original_num_channels = self.get_num_channels();
        let original_num_samples_per_channel = self.get_num_samples_per_channel();

        self.samples.resize(num_channels as usize, Vec::new());

        if num_channels > original_num_channels {
            for i in original_num_channels..num_channels {
                let ch = &mut self.samples[i as usize];
                ch.resize(original_num_samples_per_channel as usize, T::default());
                for s in ch.iter_mut() {
                    *s = T::from_f64(0.0);
                }
            }
        }
    }

    /// Sets the bit depth that save() uses.
    pub fn set_bit_depth(&mut self, num_bits_per_sample: i32) {
        self.bit_depth = num_bits_per_sample;
    }

    /// Sets the sample rate that save() uses.
    pub fn set_sample_rate(&mut self, new_sample_rate: u32) {
        self.sample_rate = new_sample_rate;
    }

    /// Loads an audio file; true if it was loaded.
    pub fn load(&mut self, file_path: &str) -> bool {
        let file_data = match std::fs::read(file_path) {
            Ok(d) => d,
            Err(_) => {
                println!("ERROR: File doesn't exist or otherwise can't load file");
                println!("{}", file_path);
                return false;
            }
        };

        self.audio_file_format = Self::determine_audio_file_format(&file_data);

        if self.audio_file_format == AudioFileFormat::Wave {
            self.decode_wave_file(&file_data)
        } else if self.audio_file_format == AudioFileFormat::Aiff {
            self.decode_aiff_file(&file_data)
        } else {
            println!("Audio File Type: Error");
            false
        }
    }

    /// The bytes [a, b) of the file, or fewer where it ends (the C++ reads past the end).
    fn bytes(file_data: &[u8], a: usize, b: usize) -> &[u8] {
        let b = b.min(file_data.len());
        &file_data[a.min(b)..b]
    }

    fn decode_wave_file(&mut self, file_data: &[u8]) -> bool {
        // HEADER CHUNK
        let header_chunk_id = Self::bytes(file_data, 0, 4);
        let format = Self::bytes(file_data, 8, 12);

        // The start points of the key chunks.
        let index_of_data_chunk = Self::get_index_of_string(file_data, "data");
        let index_of_format_chunk = Self::get_index_of_string(file_data, "fmt");

        // If the data or format chunks are not found, or the IDs/formats don't seem to be as
        // expected, it is unlikely the file can be read, so abort.
        if index_of_data_chunk == -1 || index_of_format_chunk == -1 || header_chunk_id != b"RIFF" || format != b"WAVE" {
            println!("ERROR: this doesn't seem to be a valid .WAV file");
            return false;
        }

        // FORMAT CHUNK
        let f = index_of_format_chunk;
        let audio_format = Self::two_bytes_to_int(file_data, f + 8, Endianness::LittleEndian);
        let num_channels = Self::two_bytes_to_int(file_data, f + 10, Endianness::LittleEndian);
        self.sample_rate = Self::four_bytes_to_int(file_data, f + 12, Endianness::LittleEndian) as u32;
        let num_bytes_per_second = Self::four_bytes_to_int(file_data, f + 16, Endianness::LittleEndian);
        let num_bytes_per_block = Self::two_bytes_to_int(file_data, f + 20, Endianness::LittleEndian);
        self.bit_depth = Self::two_bytes_to_int(file_data, f + 22, Endianness::LittleEndian) as i32;

        let num_bytes_per_sample = self.bit_depth / 8;

        // The audio format must be PCM.
        if audio_format != 1 {
            println!("ERROR: this is a compressed .WAV file and this library does not support decoding them at present");
            return false;
        }

        // The number of channels must be mono or stereo.
        if !(1..=2).contains(&num_channels) {
            println!("ERROR: this WAV file seems to be neither mono nor stereo (perhaps multi-track, or corrupted?)");
            return false;
        }

        // The header data must be consistent (unsigned arithmetic, as in the C++).
        let bytes_per_second_u32 =
            (num_channels as i32 as u32).wrapping_mul(self.sample_rate).wrapping_mul(self.bit_depth as u32) / 8;
        if (num_bytes_per_second as u32 != bytes_per_second_u32)
            || (num_bytes_per_block as i32 != (num_channels as i32).wrapping_mul(num_bytes_per_sample))
        {
            println!("ERROR: the header data in this WAV file seems to be inconsistent");
            return false;
        }

        // The bit depth must be 8, 16 or 24 bits.
        if self.bit_depth != 8 && self.bit_depth != 16 && self.bit_depth != 24 {
            println!("ERROR: this file has a bit depth that is not 8, 16 or 24 bits");
            return false;
        }

        // DATA CHUNK
        let d = index_of_data_chunk;
        let data_chunk_size = Self::four_bytes_to_int(file_data, d + 4, Endianness::LittleEndian);

        let num_samples = data_chunk_size / (num_channels as i32 * self.bit_depth / 8);
        let samples_start_index = index_of_data_chunk + 8;

        self.clear_audio_buffer();
        self.samples.resize(num_channels as usize, Vec::new());

        for i in 0..num_samples.max(0) {
            for channel in 0..num_channels as i32 {
                let sample_index = samples_start_index
                    .wrapping_add((num_bytes_per_block as i32).wrapping_mul(i))
                    .wrapping_add(channel * num_bytes_per_sample);
                let si = sample_index as usize;

                if self.bit_depth == 8 {
                    let sample = Self::single_byte_to_sample(file_data[si]);
                    self.samples[channel as usize].push(sample);
                } else if self.bit_depth == 16 {
                    let sample_as_int = Self::two_bytes_to_int(file_data, sample_index, Endianness::LittleEndian);
                    let sample = Self::sixteen_bit_int_to_sample(sample_as_int);
                    self.samples[channel as usize].push(sample);
                } else {
                    let mut sample_as_int =
                        ((file_data[si + 2] as i32) << 16) | ((file_data[si + 1] as i32) << 8) | file_data[si] as i32;

                    // If the 24th bit is set, this is a negative number in 24-bit world: extend
                    // the sign to 32 bits.
                    if sample_as_int & 0x800000 != 0 {
                        sample_as_int |= !0xFFFFFF;
                    }

                    let sample = T::from_i32(sample_as_int) / T::from_f64(8388608.0);
                    self.samples[channel as usize].push(sample);
                }
            }
        }

        true
    }

    fn decode_aiff_file(&mut self, file_data: &[u8]) -> bool {
        // HEADER CHUNK
        let header_chunk_id = Self::bytes(file_data, 0, 4);
        let format = Self::bytes(file_data, 8, 12);

        // The start points of the key chunks.
        let index_of_comm_chunk = Self::get_index_of_string(file_data, "COMM");
        let index_of_sound_data_chunk = Self::get_index_of_string(file_data, "SSND");

        if index_of_sound_data_chunk == -1 || index_of_comm_chunk == -1 || header_chunk_id != b"FORM" || format != b"AIFF" {
            println!("ERROR: this doesn't seem to be a valid AIFF file");
            return false;
        }

        // COMM CHUNK
        let p = index_of_comm_chunk;
        let num_channels = Self::two_bytes_to_int(file_data, p + 8, Endianness::BigEndian);
        let num_samples_per_channel = Self::four_bytes_to_int(file_data, p + 10, Endianness::BigEndian);
        self.bit_depth = Self::two_bytes_to_int(file_data, p + 14, Endianness::BigEndian) as i32;
        self.sample_rate = Self::get_aiff_sample_rate(file_data, p + 16);

        // The sample rate must have been decoded.
        if self.sample_rate == 0 {
            println!("ERROR: this AIFF file has an unsupported sample rate");
            return false;
        }

        if !(1..=2).contains(&num_channels) {
            println!("ERROR: this AIFF file seems to be neither mono nor stereo (perhaps multi-track, or corrupted?)");
            return false;
        }

        if self.bit_depth != 8 && self.bit_depth != 16 && self.bit_depth != 24 {
            println!("ERROR: this file has a bit depth that is not 8, 16 or 24 bits");
            return false;
        }

        // SSND CHUNK
        let s = index_of_sound_data_chunk;
        let sound_data_chunk_size = Self::four_bytes_to_int(file_data, s + 4, Endianness::BigEndian);
        let offset = Self::four_bytes_to_int(file_data, s + 8, Endianness::BigEndian);

        let num_bytes_per_sample = self.bit_depth / 8;
        let num_bytes_per_frame = num_bytes_per_sample * num_channels as i32;
        let total_num_audio_sample_bytes = num_samples_per_channel.wrapping_mul(num_bytes_per_frame);
        let samples_start_index = s.wrapping_add(16).wrapping_add(offset);

        // Sanity check of the data (int against size_t, as in the C++).
        let remaining = (file_data.len() as u64).wrapping_sub(samples_start_index as i64 as u64);
        if (sound_data_chunk_size.wrapping_sub(8) != total_num_audio_sample_bytes)
            || (total_num_audio_sample_bytes as i64 as u64 > remaining)
        {
            println!("ERROR: the metadatafor this file doesn't seem right");
            return false;
        }

        self.clear_audio_buffer();
        self.samples.resize(num_channels as usize, Vec::new());

        for i in 0..num_samples_per_channel.max(0) {
            for channel in 0..num_channels as i32 {
                let sample_index = samples_start_index
                    .wrapping_add(num_bytes_per_frame.wrapping_mul(i))
                    .wrapping_add(channel * num_bytes_per_sample);
                let si = sample_index as usize;

                if self.bit_depth == 8 {
                    let sample_as_signed_8bit = file_data[si] as i8;
                    let sample = T::from_i32(sample_as_signed_8bit as i32) / T::from_f64(128.0);
                    self.samples[channel as usize].push(sample);
                } else if self.bit_depth == 16 {
                    let sample_as_int = Self::two_bytes_to_int(file_data, sample_index, Endianness::BigEndian);
                    let sample = Self::sixteen_bit_int_to_sample(sample_as_int);
                    self.samples[channel as usize].push(sample);
                } else {
                    let mut sample_as_int =
                        ((file_data[si] as i32) << 16) | ((file_data[si + 1] as i32) << 8) | file_data[si + 2] as i32;

                    if sample_as_int & 0x800000 != 0 {
                        sample_as_int |= !0xFFFFFF;
                    }

                    let sample = T::from_i32(sample_as_int) / T::from_f64(8388608.0);
                    self.samples[channel as usize].push(sample);
                }
            }
        }

        true
    }

    fn get_aiff_sample_rate(file_data: &[u8], sample_rate_start_index: i32) -> u32 {
        for (rate, bytes) in AIFF_SAMPLE_RATE_TABLE.iter() {
            if Self::ten_byte_match(file_data, sample_rate_start_index, bytes, 0) {
                return *rate;
            }
        }
        0
    }

    fn ten_byte_match(v1: &[u8], start_index1: i32, v2: &[u8], start_index2: i32) -> bool {
        for i in 0..10 {
            if v1[(start_index1 + i) as usize] != v2[(start_index2 + i) as usize] {
                return false;
            }
        }
        true
    }

    fn add_sample_rate_to_aiff_data(file_data: &mut Vec<u8>, sample_rate: u32) {
        if let Some((_, bytes)) = AIFF_SAMPLE_RATE_TABLE.iter().find(|(r, _)| *r == sample_rate) {
            file_data.extend_from_slice(bytes);
        }
    }

    /// Saves the audio file; true if it was saved (the default format is Wave).
    pub fn save(&self, file_path: &str, format: AudioFileFormat) -> bool {
        if format == AudioFileFormat::Wave {
            return self.save_to_wave_file(file_path);
        } else if format == AudioFileFormat::Aiff {
            return self.save_to_aiff_file(file_path);
        }
        false
    }

    fn save_to_wave_file(&self, file_path: &str) -> bool {
        let mut file_data = Vec::new();
        let num_channels = self.get_num_channels();
        let num_samples = self.get_num_samples_per_channel();

        let data_chunk_size = num_samples.wrapping_mul(num_channels.wrapping_mul(self.bit_depth) / 8);

        // HEADER CHUNK
        Self::add_string_to_file_data(&mut file_data, "RIFF");

        // The file size in bytes is the header chunk size (4, not counting RIFF and WAVE) + the
        // format chunk size (24) + the metadata part of the data chunk plus the data chunk size.
        let file_size_in_bytes = (4 + 24 + 8i32).wrapping_add(data_chunk_size);
        Self::add_int32_to_file_data(&mut file_data, file_size_in_bytes, Endianness::LittleEndian);

        Self::add_string_to_file_data(&mut file_data, "WAVE");

        // FORMAT CHUNK
        Self::add_string_to_file_data(&mut file_data, "fmt ");
        Self::add_int32_to_file_data(&mut file_data, 16, Endianness::LittleEndian); // format chunk size (16 for PCM)
        Self::add_int16_to_file_data(&mut file_data, 1, Endianness::LittleEndian); // audio format = 1
        Self::add_int16_to_file_data(&mut file_data, num_channels as i16, Endianness::LittleEndian);
        Self::add_int32_to_file_data(&mut file_data, self.sample_rate as i32, Endianness::LittleEndian);

        let num_bytes_per_second =
            ((num_channels as u32).wrapping_mul(self.sample_rate).wrapping_mul(self.bit_depth as u32) / 8) as i32;
        Self::add_int32_to_file_data(&mut file_data, num_bytes_per_second, Endianness::LittleEndian);

        let num_bytes_per_block = num_channels.wrapping_mul(self.bit_depth / 8) as i16;
        Self::add_int16_to_file_data(&mut file_data, num_bytes_per_block, Endianness::LittleEndian);

        Self::add_int16_to_file_data(&mut file_data, self.bit_depth as i16, Endianness::LittleEndian);

        // DATA CHUNK
        Self::add_string_to_file_data(&mut file_data, "data");
        Self::add_int32_to_file_data(&mut file_data, data_chunk_size, Endianness::LittleEndian);

        for i in 0..num_samples.max(0) as usize {
            for channel in 0..num_channels as usize {
                let sample = self.samples[channel][i];
                if self.bit_depth == 8 {
                    let byte = Self::sample_to_single_byte(sample);
                    file_data.push(byte);
                } else if self.bit_depth == 16 {
                    let sample_as_int = Self::sample_to_sixteen_bit_int(sample);
                    Self::add_int16_to_file_data(&mut file_data, sample_as_int, Endianness::LittleEndian);
                } else if self.bit_depth == 24 {
                    let sample_as_int_again = (sample * T::from_f64(8388608.0)).to_i32_trunc();

                    let bytes = [
                        sample_as_int_again as u8,
                        (sample_as_int_again >> 8) as u8,
                        (sample_as_int_again >> 16) as u8,
                    ];
                    file_data.extend_from_slice(&bytes);
                } else {
                    // C++: assert(false && "Trying to write a file with unsupported bit depth").
                    return false;
                }
            }
        }

        // The sizes put in the metadata must be right.
        if (file_size_in_bytes as i64 as u64 != (file_data.len() - 8) as u64)
            || (data_chunk_size != num_samples.wrapping_mul(num_channels).wrapping_mul(self.bit_depth / 8))
        {
            println!("ERROR: couldn't save file to {}", file_path);
            return false;
        }

        Self::write_data_to_file(&file_data, file_path)
    }

    // C++: 8-bit samples are written unsigned (offset binary) as for WAV, but read back as
    // signed by decode_aiff_file.
    fn save_to_aiff_file(&self, file_path: &str) -> bool {
        let mut file_data = Vec::new();
        let num_channels = self.get_num_channels();
        let num_samples = self.get_num_samples_per_channel();

        let num_bytes_per_sample = self.bit_depth / 8;
        let num_bytes_per_frame = num_bytes_per_sample.wrapping_mul(num_channels);
        let total_num_audio_sample_bytes = num_samples.wrapping_mul(num_bytes_per_frame);
        let sound_data_chunk_size = total_num_audio_sample_bytes.wrapping_add(8);

        // HEADER CHUNK
        Self::add_string_to_file_data(&mut file_data, "FORM");

        // The file size in bytes is the header chunk size (4, not counting FORM and AIFF) + the
        // COMM chunk size (26) + the metadata part of the SSND chunk plus the data chunk size.
        let file_size_in_bytes = (4 + 26 + 16i32).wrapping_add(total_num_audio_sample_bytes);
        Self::add_int32_to_file_data(&mut file_data, file_size_in_bytes, Endianness::BigEndian);

        Self::add_string_to_file_data(&mut file_data, "AIFF");

        // COMM CHUNK
        Self::add_string_to_file_data(&mut file_data, "COMM");
        Self::add_int32_to_file_data(&mut file_data, 18, Endianness::BigEndian); // commChunkSize
        Self::add_int16_to_file_data(&mut file_data, num_channels as i16, Endianness::BigEndian);
        Self::add_int32_to_file_data(&mut file_data, num_samples, Endianness::BigEndian);
        Self::add_int16_to_file_data(&mut file_data, self.bit_depth as i16, Endianness::BigEndian);
        Self::add_sample_rate_to_aiff_data(&mut file_data, self.sample_rate);

        // SSND CHUNK
        Self::add_string_to_file_data(&mut file_data, "SSND");
        Self::add_int32_to_file_data(&mut file_data, sound_data_chunk_size, Endianness::BigEndian);
        Self::add_int32_to_file_data(&mut file_data, 0, Endianness::BigEndian); // offset
        Self::add_int32_to_file_data(&mut file_data, 0, Endianness::BigEndian); // block size

        for i in 0..num_samples.max(0) as usize {
            for channel in 0..num_channels as usize {
                let sample = self.samples[channel][i];
                if self.bit_depth == 8 {
                    let byte = Self::sample_to_single_byte(sample);
                    file_data.push(byte);
                } else if self.bit_depth == 16 {
                    let sample_as_int = Self::sample_to_sixteen_bit_int(sample);
                    Self::add_int16_to_file_data(&mut file_data, sample_as_int, Endianness::BigEndian);
                } else if self.bit_depth == 24 {
                    let sample_as_int_again = (sample * T::from_f64(8388608.0)).to_i32_trunc();

                    let bytes = [
                        (sample_as_int_again >> 16) as u8,
                        (sample_as_int_again >> 8) as u8,
                        sample_as_int_again as u8,
                    ];
                    file_data.extend_from_slice(&bytes);
                } else {
                    // C++: assert(false && "Trying to write a file with unsupported bit depth").
                    return false;
                }
            }
        }

        if (file_size_in_bytes as i64 as u64 != (file_data.len() - 8) as u64)
            || (sound_data_chunk_size != num_samples.wrapping_mul(num_bytes_per_frame).wrapping_add(8))
        {
            println!("ERROR: couldn't save file to {}", file_path);
            return false;
        }

        Self::write_data_to_file(&file_data, file_path)
    }

    fn write_data_to_file(file_data: &[u8], file_path: &str) -> bool {
        std::fs::write(file_path, file_data).is_ok()
    }

    fn add_string_to_file_data(file_data: &mut Vec<u8>, s: &str) {
        file_data.extend_from_slice(s.as_bytes());
    }

    fn add_int32_to_file_data(file_data: &mut Vec<u8>, i: i32, endianness: Endianness) {
        if endianness == Endianness::LittleEndian {
            file_data.extend_from_slice(&i.to_le_bytes());
        } else {
            file_data.extend_from_slice(&i.to_be_bytes());
        }
    }

    fn add_int16_to_file_data(file_data: &mut Vec<u8>, i: i16, endianness: Endianness) {
        if endianness == Endianness::LittleEndian {
            file_data.extend_from_slice(&i.to_le_bytes());
        } else {
            file_data.extend_from_slice(&i.to_be_bytes());
        }
    }

    fn clear_audio_buffer(&mut self) {
        self.samples.clear();
    }

    fn determine_audio_file_format(file_data: &[u8]) -> AudioFileFormat {
        let header = Self::bytes(file_data, 0, 4);

        if header == b"RIFF" {
            AudioFileFormat::Wave
        } else if header == b"FORM" {
            AudioFileFormat::Aiff
        } else {
            AudioFileFormat::Error
        }
    }

    fn four_bytes_to_int(source: &[u8], start_index: i32, endianness: Endianness) -> i32 {
        let s = start_index as usize;
        let b = [source[s], source[s + 1], source[s + 2], source[s + 3]];
        if endianness == Endianness::LittleEndian {
            i32::from_le_bytes(b)
        } else {
            i32::from_be_bytes(b)
        }
    }

    fn two_bytes_to_int(source: &[u8], start_index: i32, endianness: Endianness) -> i16 {
        let s = start_index as usize;
        let b = [source[s], source[s + 1]];
        if endianness == Endianness::LittleEndian {
            i16::from_le_bytes(b)
        } else {
            i16::from_be_bytes(b)
        }
    }

    // C++: the loop runs while i < size - length, so a string that ends the file is not found.
    fn get_index_of_string(source: &[u8], string_to_search_for: &str) -> i32 {
        let s = string_to_search_for.as_bytes();
        let string_length = s.len();
        if source.len() < string_length {
            return -1; // C++: the unsigned bound wraps and the search reads past the end
        }

        for i in 0..source.len() - string_length {
            if &source[i..i + string_length] == s {
                return i as i32;
            }
        }

        -1
    }

    fn sixteen_bit_int_to_sample(sample: i16) -> T {
        T::from_i32(sample as i32) / T::from_f64(32768.0)
    }

    fn sample_to_sixteen_bit_int(sample: T) -> i16 {
        let sample = Self::clamp(sample, T::from_f64(-1.0), T::from_f64(1.0));
        // static_cast<int16_t>(double): in range after the clamp; NaN gives 0 as on x86-64.
        (sample.to_f64() * 32767.0) as i16
    }

    fn sample_to_single_byte(sample: T) -> u8 {
        let mut sample = Self::clamp(sample, T::from_f64(-1.0), T::from_f64(1.0));
        sample = T::from_f64((sample.to_f64() + 1.0) / 2.0);
        (sample.to_f64() * 255.0) as u8
    }

    fn single_byte_to_sample(sample: u8) -> T {
        T::from_i32(sample as i32 - 128) / T::from_f64(128.0)
    }

    /// std::min then std::max, with their NaN behaviour.
    fn clamp(mut value: T, min_value: T, max_value: T) -> T {
        // std::min(a, b) = (b < a) ? b : a
        if max_value < value {
            value = max_value;
        }
        // std::max(a, b) = (a < b) ? b : a
        if value < min_value {
            value = min_value;
        }
        value
    }
}
