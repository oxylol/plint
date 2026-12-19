//! One push to Filip's phone, the way that rings: straight through ntfy.sh on the private topic TM_PUSH_TOPIC
//! (.env), with Plint's own ntfy (topic plint) when ntfy.sh does not take it or no topic is set. The same route as
//! scripts/travmodellen-notify.py. Only the two values it needs are read from .env; the topic is never logged.
//!
//! TVC_PUSH_OUT=<file> stubs the sender for tests: the message is appended to that file as JSON and nothing is sent.

use std::fs;
use std::io::Write;
use std::time::Duration;

const ENV_FILE: &str = "/opt/plint/.env";

fn env_values(names: &[&str]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(s) = fs::read_to_string(ENV_FILE) {
        for line in s.lines() {
            if let Some((k, v)) = line.trim().split_once('=') {
                if names.contains(&k.trim()) {
                    out.push((k.trim().to_string(), v.trim().trim_matches('"').trim_matches('\'').to_string()));
                }
            }
        }
    }
    out
}

fn post(agent: &ureq::Agent, url: &str, msg: &serde_json::Value, token: Option<&str>) -> Result<(), String> {
    let mut req = agent.post(url).set("Content-Type", "application/json");
    if let Some(t) = token.filter(|t| !t.is_empty()) {
        req = req.set("Authorization", &format!("Bearer {t}"));
    }
    req.send_string(&msg.to_string()).map(|_| ()).map_err(|e| match e {
        ureq::Error::Status(c, _) => format!("HTTP {c}"),
        e => e.kind().to_string(),
    })
}

/// What the sender would use, without the values: for a check that .env holds them.
pub fn describe() -> String {
    let cfg = env_values(&["TM_PUSH_TOPIC", "NTFY_TOKEN"]);
    let has = |k: &str| cfg.iter().any(|(n, v)| n == k && !v.is_empty());
    format!(
        "TM_PUSH_TOPIC in .env: {} · NTFY_TOKEN in .env: {} · route: {}",
        if has("TM_PUSH_TOPIC") { "yes" } else { "NO" },
        if has("NTFY_TOKEN") { "yes" } else { "no" },
        if has("TM_PUSH_TOPIC") { "ntfy.sh private topic, Plint's ntfy if that fails" } else { "Plint's ntfy only" }
    )
}

/// Returns where it went, or Err when no server took it.
pub fn send(title: &str, body: &str) -> Result<String, String> {
    let msg = serde_json::json!({"title": title, "message": body, "priority": 4, "tags": ["warning"]});
    if let Ok(out) = std::env::var("TVC_PUSH_OUT") {
        let mut f = fs::OpenOptions::new().create(true).append(true).open(&out).map_err(|e| e.to_string())?;
        writeln!(f, "{msg}").map_err(|e| e.to_string())?;
        return Ok("stub".into());
    }
    let mut cfg = env_values(&["TM_PUSH_TOPIC", "NTFY_TOKEN"]);
    // TVC_PUSH_TOPIC: a throwaway ntfy.sh topic for a test of the route (never reaches the phone)
    if let Ok(t) = std::env::var("TVC_PUSH_TOPIC") {
        cfg.retain(|(k, _)| k != "TM_PUSH_TOPIC");
        cfg.push(("TM_PUSH_TOPIC".into(), t));
    }
    let get = |k: &str| cfg.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(15)).build();
    if let Some(topic) = get("TM_PUSH_TOPIC").filter(|t| !t.is_empty()) {
        let mut m = msg.clone();
        m["topic"] = serde_json::Value::String(topic);
        match post(&agent, "https://ntfy.sh/", &m, None) {
            Ok(()) => return Ok("ntfy.sh".into()),
            Err(e) => eprintln!("ntfy.sh did not take it: {e}"),
        }
    }
    let mut m = msg;
    m["topic"] = serde_json::Value::String("plint".into());
    post(&agent, "http://127.0.0.1:8070/", &m, get("NTFY_TOKEN").as_deref())
        .map(|_| "Plint's ntfy".to_string())
        .map_err(|e| format!("Plint's ntfy did not take it either: {e}"))
}
