//! Numbers as American English words: cardinals, ordinals, years, decimals, times, money.
//! Every function returns lower-case words separated by single spaces.

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const TENS: [&str; 10] =
    ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES: [&str; 6] = ["", "thousand", "million", "billion", "trillion", "quadrillion"];

fn below_thousand(n: u64, out: &mut Vec<&'static str>) {
    let h = n / 100;
    let r = n % 100;
    if h > 0 {
        out.push(ONES[h as usize]);
        out.push("hundred");
    }
    if r > 0 {
        if r < 20 {
            out.push(ONES[r as usize]);
        } else {
            out.push(TENS[(r / 10) as usize]);
            if r % 10 > 0 {
                out.push(ONES[(r % 10) as usize]);
            }
        }
    }
}

/// 1234 → "one thousand two hundred thirty four" (American: no "and").
pub fn cardinal(n: u64) -> String {
    if n == 0 {
        return "zero".into();
    }
    if n >= 1_000_000_000_000_000_000 {
        return digits(&n.to_string());
    }
    let mut groups = Vec::new();
    let mut m = n;
    while m > 0 {
        groups.push(m % 1000);
        m /= 1000;
    }
    let mut out = Vec::new();
    for (i, &g) in groups.iter().enumerate().rev() {
        if g == 0 {
            continue;
        }
        below_thousand(g, &mut out);
        if i > 0 {
            out.push(SCALES[i]);
        }
    }
    out.join(" ")
}

/// Digit by digit: "007" → "zero zero seven".
pub fn digits(s: &str) -> String {
    s.chars()
        .filter_map(|c| c.to_digit(10))
        .map(|d| ONES[d as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn ordinal_word(w: &str) -> String {
    match w {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        _ if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        _ => format!("{w}th"),
    }
}

/// 21 → "twenty first".
pub fn ordinal(n: u64) -> String {
    let c = cardinal(n);
    match c.rsplit_once(' ') {
        Some((head, last)) => format!("{head} {}", ordinal_word(last)),
        None => ordinal_word(&c),
    }
}

/// Is a bare four-digit number read as a year? (1100 to 2099.)
pub fn is_year(n: u64) -> bool {
    (1100..=2099).contains(&n)
}

/// 1984 → "nineteen eighty four", 1905 → "nineteen oh five", 1900 → "nineteen hundred",
/// 2005 → "two thousand five", 2024 → "twenty twenty four".
pub fn year(n: u64) -> String {
    if n % 1000 == 0 || (2000..2010).contains(&n) || !(1000..10000).contains(&n) {
        return cardinal(n);
    }
    let hi = cardinal(n / 100);
    let lo = n % 100;
    if lo == 0 {
        format!("{hi} hundred")
    } else if lo < 10 {
        format!("{hi} oh {}", ONES[lo as usize])
    } else {
        format!("{hi} {}", cardinal(lo))
    }
}

/// The plural of a number's last word: "nineteen nineties", "twenties", "sixes".
pub fn plural(words: &str) -> String {
    let (head, last) = match words.rsplit_once(' ') {
        Some((h, l)) => (format!("{h} "), l.to_string()),
        None => (String::new(), words.to_string()),
    };
    let last = if let Some(stem) = last.strip_suffix('y') {
        format!("{stem}ies")
    } else if last.ends_with('x') {
        format!("{last}es")
    } else {
        format!("{last}s")
    };
    format!("{head}{last}")
}

/// "3.14" → "three point one four"; the integer part may have thousands commas.
pub fn decimal(int_part: &str, frac: &str) -> String {
    let int: String = int_part.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut s = if int.is_empty() {
        String::new()
    } else {
        format!("{} ", number_string(&int))
    };
    s.push_str("point ");
    s.push_str(&digits(frac));
    s
}

/// A run of digits as a cardinal; very long runs are read digit by digit; a leading zero
/// (as in "007") is read digit by digit too.
pub fn number_string(d: &str) -> String {
    let d: String = d.chars().filter(|c| c.is_ascii_digit()).collect();
    if d.is_empty() {
        return String::new();
    }
    if d.len() > 1 && d.starts_with('0') {
        return digits(&d);
    }
    match d.parse::<u64>() {
        Ok(n) if d.len() <= 18 => cardinal(n),
        _ => digits(&d),
    }
}

/// 3:45 → "three forty five", 3:05 → "three oh five", 3:00 → "three o'clock" (or just
/// "three" when am/pm follows).
pub fn time(h: u64, m: u64, before_am_pm: bool) -> String {
    let hs = cardinal(h);
    if m == 0 {
        if before_am_pm {
            hs
        } else {
            format!("{hs} o'clock")
        }
    } else if m < 10 {
        format!("{hs} oh {}", ONES[m as usize])
    } else {
        format!("{hs} {}", cardinal(m))
    }
}

/// Money in a currency with a main unit and a hundredth: "$5.50" → "five dollars and fifty
/// cents". `units` = (singular, plural) for the main unit, `cents` likewise or `None` (kronor:
/// "twelve kronor fifty").
pub fn money(
    int_part: &str,
    frac: Option<&str>,
    units: (&str, &str),
    cents: Option<(&str, &str)>,
) -> String {
    let int: String = int_part.chars().filter(|c| c.is_ascii_digit()).collect();
    let whole: u64 = int.parse().unwrap_or(0);
    let frac = frac.filter(|f| !f.is_empty());
    let hundredths = frac.map(|f| {
        let two: String = f.chars().chain("00".chars()).take(2).collect();
        two.parse::<u64>().unwrap_or(0)
    });
    let unit = |n: u64| if n == 1 { units.0 } else { units.1 };
    let main = format!("{} {}", number_string(if int.is_empty() { "0" } else { &int }), unit(whole));
    match (hundredths, cents) {
        (None, _) | (Some(0), _) => main,
        (Some(c), Some(cu)) => {
            let cw = format!("{} {}", cardinal(c), if c == 1 { cu.0 } else { cu.1 });
            if whole == 0 {
                cw
            } else {
                format!("{main} and {cw}")
            }
        }
        (Some(c), None) => format!("{main} {}", cardinal(c)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cardinals() {
        assert_eq!(cardinal(0), "zero");
        assert_eq!(cardinal(13), "thirteen");
        assert_eq!(cardinal(42), "forty two");
        assert_eq!(cardinal(105), "one hundred five");
        assert_eq!(cardinal(1_000_000), "one million");
        assert_eq!(cardinal(2_500_017), "two million five hundred thousand seventeen");
    }

    #[test]
    fn ordinals() {
        assert_eq!(ordinal(1), "first");
        assert_eq!(ordinal(22), "twenty second");
        assert_eq!(ordinal(40), "fortieth");
        assert_eq!(ordinal(100), "one hundredth");
    }

    #[test]
    fn years() {
        assert_eq!(year(1984), "nineteen eighty four");
        assert_eq!(year(1905), "nineteen oh five");
        assert_eq!(year(1900), "nineteen hundred");
        assert_eq!(year(2005), "two thousand five");
        assert_eq!(year(2024), "twenty twenty four");
        assert_eq!(year(2000), "two thousand");
    }

    #[test]
    fn money_and_time() {
        assert_eq!(money("5", Some("50"), ("dollar", "dollars"), Some(("cent", "cents"))),
            "five dollars and fifty cents");
        assert_eq!(money("1", None, ("dollar", "dollars"), Some(("cent", "cents"))), "one dollar");
        assert_eq!(money("0", Some("99"), ("dollar", "dollars"), Some(("cent", "cents"))),
            "ninety nine cents");
        assert_eq!(time(3, 45, false), "three forty five");
        assert_eq!(time(3, 5, false), "three oh five");
        assert_eq!(time(3, 0, false), "three o'clock");
    }
}
