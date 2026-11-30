// What every comparison with the C++ reference needs: run an oracle, read its numbers, compare.
#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;

/// Where reference/build.sh puts VocalTractLab's source and the oracle tools.
pub fn ref_dir() -> PathBuf {
    PathBuf::from(std::env::var("TRACT_REF").unwrap_or_else(|_| "/mnt/storage/plint/tract".into()))
}

/// The C++ speaker file the port is checked with.
pub fn speaker_file() -> PathBuf {
    ref_dir().join("vtl-src/resources/JD3.speaker")
}

/// A file from VocalTractLab's own examples or test resources, e.g. "examples/apfelsine.seg".
pub fn vtl_file(rel: &str) -> PathBuf {
    ref_dir().join("vtl-src").join(rel)
}

/// A scratch folder for one test's files.
pub fn scratch(name: &str) -> PathBuf {
    let d = ref_dir().join("scratch").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Runs oracle `name` with `args` and returns what it printed. A missing oracle fails the test:
/// a comparison that did not run must not pass.
pub fn oracle(name: &str, args: &[&str]) -> String {
    let bin = ref_dir().join("vtl-build/bin").join(name);
    assert!(bin.exists(), "no oracle {}: run reference/build.sh {name}", bin.display());
    let out = Command::new(&bin).args(args).output().expect("oracle did not start");
    assert!(out.status.success(), "oracle {name} failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

/// Every number in the text (whitespace separated; anything else is skipped).
pub fn numbers(text: &str) -> Vec<f64> {
    text.split_whitespace().filter_map(|w| w.parse::<f64>().ok()).collect()
}

/// Fails with the first and the largest difference when `got` and `want` differ by more than `tol`
/// (relative to max(1, |want|)). Use tol = 0.0 to ask for the last bit.
pub fn assert_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: {} numbers, the C++ has {}", got.len(), want.len());
    let mut worst = (0.0f64, 0usize);
    let mut first = None;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let same = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
        let d = if same { 0.0 } else { (g - w).abs() / w.abs().max(1.0) };
        if !same && first.is_none() && !(d <= tol) {
            first = Some(i);
        }
        if !(d <= worst.0) {
            worst = (d, i);
        }
    }
    if let Some(i) = first {
        panic!(
            "{what}: differs first at [{i}] (got {}, C++ {}); largest relative difference {:e} at [{}] of {}",
            got[i], want[i], worst.0, worst.1, got.len()
        );
    }
}
