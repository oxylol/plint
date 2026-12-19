//! The spool: bodies byte for byte, sha256 in the index, an unchanged body becomes same_as, and `check` finds a
//! damaged or missing body. Writes to a folder under /tmp and removes it.
use std::fs;
use travvault_collect::spool::{sha256_hex, Fetched, Spool};
use travvault_collect::status::check;
use travvault_collect::timeutil::parse_utc_stamp;

#[test]
fn same_as_and_check() {
    let root = std::env::temp_dir().join(format!("tvc-spool-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let sp = Spool::new(&root);
    let t0 = parse_utc_stamp("2026-12-19T12:00:00Z").unwrap();
    let body_a = br#"{"status":"bettable","x":1}"#;
    let body_b = br#"{"status":"bettable","x":2}"#;
    let f = |t, body: &'static [u8], status| Fetched { t, kind: "game", id: "V75_2026-12-19_18_5", url: "u", status, body, age: Some(12), err: None };
    let l1 = sp.record(&f(t0, body_a, 200), None).unwrap();
    assert_eq!(l1.sha256.as_deref(), Some(sha256_hex(body_a).as_str()));
    let file1 = l1.file.clone().unwrap();
    assert_eq!(file1, "2026-12-19/game/V75_2026-12-19_18_5/20261219T120000Z.json");
    assert_eq!(fs::read(root.join(&file1)).unwrap(), body_a);
    // the same body again: no new file
    let l2 = sp.record(&f(t0 + 60, body_a, 200), Some((l1.sha256.as_deref().unwrap(), &file1))).unwrap();
    assert_eq!(l2.same_as.as_deref(), Some(file1.as_str()));
    assert!(l2.file.is_none());
    // a changed body: a new file
    let l3 = sp.record(&f(t0 + 120, body_b, 200), Some((l1.sha256.as_deref().unwrap(), &file1))).unwrap();
    let file3 = l3.file.clone().unwrap();
    // a refusal: a line, no body
    let l4 = sp.record(&f(t0 + 180, b"busy", 429), None).unwrap();
    assert!(l4.file.is_none() && l4.same_as.is_none() && l4.sha256.is_none());
    // the same second twice: a second file name
    let l5 = sp.record(&f(t0 + 120, body_a, 200), Some((l3.sha256.as_deref().unwrap(), &file3))).unwrap();
    assert!(l5.file.as_deref().unwrap().ends_with("20261219T120200Z-1.json"));
    // next UTC day: identical body is kept again (a day folder stands alone)
    let l6 = sp.record(&f(t0 + 86400, body_a, 200), Some((l5.sha256.as_deref().unwrap(), l5.file.as_deref().unwrap()))).unwrap();
    assert!(l6.file.as_deref().unwrap().starts_with("2026-12-20/"));
    let lines = sp.read_index("2026-12-19");
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0].age, Some(12));

    let (n, problems) = check(&root, "2026-12-19");
    assert_eq!(n, 5);
    assert!(problems.is_empty(), "{problems:?}");

    // damage one body: check must say so
    fs::write(root.join(&file3), b"{}").unwrap();
    let (_, problems) = check(&root, "2026-12-19");
    assert!(problems.iter().any(|p| p.contains("sha256 does not match")), "{problems:?}");
    // a stray body no line names
    fs::write(root.join("2026-12-19/game/V75_2026-12-19_18_5/stray.json"), b"{}").unwrap();
    let (_, problems) = check(&root, "2026-12-19");
    assert!(problems.iter().any(|p| p.contains("no index line names it")), "{problems:?}");
    // clean_day removes the stray and half-written files, not the named ones
    fs::write(root.join("2026-12-19/game/V75_2026-12-19_18_5/x.json.tmp"), b"{").unwrap();
    assert_eq!(sp.clean_day("2026-12-19"), 2);
    assert!(root.join(&file1).exists());
    fs::remove_dir_all(&root).unwrap();
}
