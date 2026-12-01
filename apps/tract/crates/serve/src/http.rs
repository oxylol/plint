//! A small HTTP/1.1 layer on std's sockets: one request per connection (every response says
//! `Connection: close`), request bodies by Content-Length only, hard limits on the head, the body
//! and the time a client may take to send them. An answer is whole (`Response`, with its
//! Content-Length) or streamed (`Streamed`: chunked, each piece sent as it is made).

use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

/// Largest request head (request line and headers).
pub const MAX_HEAD: usize = 16 * 1024;
/// Largest request body. A text is at most 1000 characters; this leaves room for JSON escapes.
pub const MAX_BODY: usize = 64 * 1024;
/// Time a client has to send the whole request, and the longest silence within it.
pub const REQUEST_TIME: Duration = Duration::from_secs(20);
pub const READ_GAP: Duration = Duration::from_secs(10);
/// Longest a single write may block (a client that stops reading the WAV).
pub const WRITE_TIME: Duration = Duration::from_secs(60);
/// The same for a piece of a streamed answer: the render waits on it, and so does the line.
pub const STREAM_WRITE_TIME: Duration = Duration::from_secs(15);

pub struct Request {
    pub method: String,
    /// The path, percent-decoded ("/api/say").
    pub path: String,
    /// The raw query string, without the "?".
    pub query: String,
    /// Header names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Asked in HTTP/1.0, which has no chunked answers.
    pub http10: bool,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    /// A query parameter's raw value ("plan=1" gives Some("1"); "plan" alone gives Some("")).
    pub fn query_param(&self, name: &str) -> Option<String> {
        self.query.split('&').find_map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (percent_decode(k).as_deref() == Some(name)).then(|| percent_decode(v).unwrap_or_default())
        })
    }
}

/// Why no request could be read. Each maps to an answer, or to closing without one.
#[derive(Debug)]
pub enum ReadError {
    /// The client closed before sending anything (or timed out before the first byte).
    Closed,
    Timeout,
    Bad(&'static str),
    HeadTooLarge,
    BodyTooLarge(usize),
    LengthRequired,
    Io(#[allow(dead_code)] io::Error),
}

impl ReadError {
    /// The answer to send, if any: (status, message).
    pub fn answer(&self) -> Option<(u16, String)> {
        match self {
            ReadError::Closed | ReadError::Io(_) => None,
            ReadError::Timeout => Some((408, "the request took too long to arrive".into())),
            ReadError::Bad(m) => Some((400, format!("bad request: {m}"))),
            ReadError::HeadTooLarge => Some((431, format!("the request head is over {MAX_HEAD} bytes"))),
            ReadError::BodyTooLarge(n) => Some((413, format!("the body is {n} bytes; at most {MAX_BODY}"))),
            ReadError::LengthRequired => Some((411, "send the body with a Content-Length".into())),
        }
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Read into `buf` until `done(buf)` or the deadline; `Ok(false)` when the client closed first.
fn fill(stream: &mut TcpStream, buf: &mut Vec<u8>, deadline: Instant, limit: usize, done: impl Fn(&[u8]) -> bool) -> Result<bool, ReadError> {
    let mut chunk = [0u8; 8192];
    while !done(buf) {
        let now = Instant::now();
        if now >= deadline {
            return Err(ReadError::Timeout);
        }
        stream.set_read_timeout(Some((deadline - now).min(READ_GAP))).map_err(ReadError::Io)?;
        let want = chunk.len().min(limit.saturating_sub(buf.len()).max(1));
        match stream.read(&mut chunk[..want]) {
            Ok(0) => return Ok(false),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => return Err(ReadError::Timeout),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(ReadError::Io(e)),
        }
        if buf.len() > limit {
            return Ok(true);
        }
    }
    Ok(true)
}

/// Read one request: the head, then (after a `100 Continue` if the client asks for one) the body.
pub fn read_request(stream: &mut TcpStream) -> Result<Request, ReadError> {
    let deadline = Instant::now() + REQUEST_TIME;
    let mut buf = Vec::with_capacity(2048);
    let complete = match fill(stream, &mut buf, deadline, MAX_HEAD, |b| find(b, b"\r\n\r\n").is_some()) {
        Ok(c) => c,
        // an idle connection (a browser's preconnect) that never said anything: just close it
        Err(ReadError::Timeout) if buf.is_empty() => return Err(ReadError::Closed),
        Err(e) => return Err(e),
    };
    let Some(end) = find(&buf, b"\r\n\r\n") else {
        if buf.len() > MAX_HEAD {
            return Err(ReadError::HeadTooLarge);
        }
        return Err(if buf.is_empty() || !complete { ReadError::Closed } else { ReadError::Bad("the head does not end") });
    };
    if end > MAX_HEAD {
        return Err(ReadError::HeadTooLarge);
    }
    let head = std::str::from_utf8(&buf[..end]).map_err(|_| ReadError::Bad("the head is not text"))?;
    let mut lines = head.split("\r\n");
    let line = lines.next().unwrap_or("");
    let mut it = line.split(' ');
    let (method, target, version) = match (it.next(), it.next(), it.next(), it.next()) {
        (Some(m), Some(t), Some(v), None) if !m.is_empty() && !t.is_empty() => (m, t, v),
        _ => return Err(ReadError::Bad("the request line is not METHOD /path HTTP/1.1")),
    };
    if !method.bytes().all(|c| c.is_ascii_uppercase()) {
        return Err(ReadError::Bad("the method is not a word in capitals"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(ReadError::Bad("only HTTP/1.0 and 1.1 are spoken here"));
    }
    if !target.starts_with('/') {
        return Err(ReadError::Bad("the target must be a path"));
    }
    let (raw_path, query) = target.split_once('?').unwrap_or((target, ""));
    let path = percent_decode(raw_path).ok_or(ReadError::Bad("the path is not valid percent-encoded UTF-8"))?;
    let (method, query, http10) = (method.to_string(), query.to_string(), version == "HTTP/1.0");

    let mut headers = Vec::new();
    for l in lines {
        if l.starts_with(' ') || l.starts_with('\t') {
            return Err(ReadError::Bad("folded headers are not accepted"));
        }
        let (k, v) = l.split_once(':').ok_or(ReadError::Bad("a header without a colon"))?;
        if k.is_empty() || !k.bytes().all(|c| c.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&c)) {
            return Err(ReadError::Bad("a header name with odd characters"));
        }
        headers.push((k.to_ascii_lowercase(), v.trim().to_string()));
    }
    fn req_headers<'a>(h: &'a [(String, String)], name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        h.iter().filter(move |(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    if req_headers(&headers, "transfer-encoding").next().is_some() {
        return Err(ReadError::LengthRequired);
    }
    let mut length: Option<usize> = None;
    for v in req_headers(&headers, "content-length") {
        let n: usize = v.parse().map_err(|_| ReadError::Bad("Content-Length is not a number"))?;
        if length.is_some_and(|l| l != n) {
            return Err(ReadError::Bad("two different Content-Lengths"));
        }
        length = Some(n);
    }
    let length = length.unwrap_or(0);
    if length > MAX_BODY {
        return Err(ReadError::BodyTooLarge(length));
    }
    let already = buf.len() - (end + 4);
    if length > already && req_headers(&headers, "expect").any(|v| v.eq_ignore_ascii_case("100-continue")) {
        stream.set_write_timeout(Some(WRITE_TIME)).map_err(ReadError::Io)?;
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(ReadError::Io)?;
    }
    let mut body = buf.split_off(end + 4);
    if body.len() < length {
        let got = fill(stream, &mut body, deadline, length, |b| b.len() >= length)?;
        if !got || body.len() < length {
            return Err(ReadError::Bad("the body is shorter than its Content-Length"));
        }
    }
    body.truncate(length);
    Ok(Request { method, path, query, headers, body, http10 })
}

/// Percent-decode; `None` if an escape is broken or the result is not UTF-8. "+" stays "+".
pub fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = b.get(i + 1..i + 3)?;
            let h = std::str::from_utf8(hex).ok()?;
            out.push(u8::from_str_radix(h, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn new(status: u16, content_type: &str, body: Vec<u8>) -> Response {
        Response { status, headers: vec![("Content-Type".into(), content_type.into())], body }
    }
    pub fn json(status: u16, v: &serde_json::Value) -> Response {
        Response::new(status, "application/json; charset=utf-8", v.to_string().into_bytes()).with("Cache-Control", "no-store")
    }
    pub fn error(status: u16, message: impl Into<String>) -> Response {
        Response::json(status, &serde_json::json!({ "error": message.into() }))
    }
    pub fn with(mut self, k: &str, v: impl Into<String>) -> Response {
        self.headers.push((k.into(), v.into()));
        self
    }
}

pub fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        304 => "Not Modified",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

/// Write a response; `head_only` for HEAD (the length is still the body's).
pub fn write_response(stream: &mut TcpStream, r: &Response, head_only: bool) -> io::Result<()> {
    stream.set_write_timeout(Some(WRITE_TIME))?;
    let mut head = format!("HTTP/1.1 {} {}\r\n", r.status, reason(r.status));
    for (k, v) in &r.headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    if r.status != 304 {
        head.push_str(&format!("Content-Length: {}\r\n", r.body.len()));
    }
    head.push_str("X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    if !head_only && r.status != 304 {
        stream.write_all(&r.body)?;
    }
    stream.flush()
}

/// A streamed answer: the head goes out at once, then each piece as it is made, as a chunk of
/// its own (HTTP/1.1 chunked; a 1.0 client gets the bare bytes and the close as the end).
/// `finish` ends the body properly; it is for the caller to say in the body itself whether it
/// is all there (the stream of /api/say announces its length first and closes with a last line).
pub struct Streamed<'a> {
    out: &'a TcpStream,
    chunked: bool,
    piece: Vec<u8>,
}

impl<'a> Streamed<'a> {
    /// Send the head. `headers` as for a `Response` (the Content-Type among them).
    pub fn start(stream: &'a TcpStream, status: u16, headers: &[(&str, String)], http10: bool) -> io::Result<Streamed<'a>> {
        stream.set_write_timeout(Some(STREAM_WRITE_TIME))?;
        let mut head = format!("HTTP/1.1 {} {}\r\n", status, reason(status));
        for (k, v) in headers {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }
        if !http10 {
            head.push_str("Transfer-Encoding: chunked\r\n");
        }
        head.push_str("X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n");
        let mut out = stream;
        out.write_all(head.as_bytes())?;
        Ok(Streamed { out: stream, chunked: !http10, piece: Vec::new() })
    }

    /// Send a piece now, in one write. An empty piece is nothing (it would end a chunked body).
    pub fn send(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        if !self.chunked {
            return self.out.write_all(data);
        }
        self.piece.clear();
        self.piece.extend_from_slice(format!("{:x}\r\n", data.len()).as_bytes());
        self.piece.extend_from_slice(data);
        self.piece.extend_from_slice(b"\r\n");
        self.out.write_all(&self.piece)
    }

    /// The end of the body.
    pub fn finish(mut self) -> io::Result<()> {
        if self.chunked {
            self.out.write_all(b"0\r\n\r\n")?;
        }
        self.out.flush()
    }
}

/// Close after a response: stop sending, then drain what the client may still be sending (a body
/// that was refused) for a moment, so the close does not reset the connection under the answer.
pub fn linger_close(stream: &mut TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let until = Instant::now() + Duration::from_millis(1500);
    let mut sink = [0u8; 8192];
    let mut drained = 0usize;
    while Instant::now() < until && drained < 1 << 20 {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
        match stream.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

/// Whether the client has gone (closed its side) while its request waited. A client that only
/// half-closes would look gone too; HTTP clients do not do that.
pub fn client_gone(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let gone = match stream.peek(&mut [0u8; 1]) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    };
    let _ = stream.set_nonblocking(false);
    gone
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_percent_escapes() {
        assert_eq!(percent_decode("/a%20b").as_deref(), Some("/a b"));
        assert_eq!(percent_decode("/%E2%9C%93").as_deref(), Some("/✓"));
        assert_eq!(percent_decode("/%2"), None);
        assert_eq!(percent_decode("/%zz"), None);
        assert_eq!(percent_decode("/%ff"), None);
    }
}
