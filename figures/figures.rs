//! Draws the SVG figures in this directory from the committed `*_RESULTS.txt` files.
//! Run from the repository root: `cargo run --release --bin figures`.

use std::fmt::Write as _;
use std::fs;

const W: f64 = 760.0;
const BLUE: &str = "#2a78d6";
const ORANGE: &str = "#eb6834";
const MUTE: &str = "#8c8a84";
const INK: &str = "#111111";

fn open(h: f64, label: &str) -> String {
    let mut s = String::new();
    write!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" class=\"scs-fig\" viewBox=\"0 0 {} {}\" role=\"img\" aria-label=\"{}\">\
<style>svg.scs-fig text{{font-family:'JetBrains Mono',ui-monospace,Menlo,monospace;font-size:12px;fill:#52514e}}\
svg.scs-fig text.k{{fill:#0b0b0b}}svg.scs-fig text.b{{fill:#0b0b0b;font-weight:600}}\
svg.scs-fig .grid{{stroke:#e6e5e0;stroke-width:1}}svg.scs-fig .ref{{stroke:#0b0b0b;stroke-width:1;stroke-dasharray:4 3}}</style>\n",
        W, h, label
    )
    .unwrap();
    s
}

fn text(s: &mut String, x: f64, y: f64, anchor: &str, class: &str, fill: Option<&str>, t: &str) {
    let fill = fill.map(|f| format!(" style=\"fill:{}\"", f)).unwrap_or_default();
    writeln!(s, "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"{}\" class=\"{}\"{}>{}</text>", x, y, anchor, class, fill, t).unwrap();
}

fn polyline(s: &mut String, pts: &[(f64, f64)], color: &str, title: &str) {
    let p: Vec<String> = pts.iter().map(|(x, y)| format!("{:.1},{:.1}", x, y)).collect();
    writeln!(s, "<polyline points=\"{}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2\"/>", p.join(" "), color).unwrap();
    for (x, y) in pts {
        writeln!(s, "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4\" fill=\"{}\" stroke=\"#fff\" stroke-width=\"2\"><title>{}</title></circle>", x, y, color, title).unwrap();
    }
}

struct GreedyRow {
    name: String,
    ub: f64,
    w: f64,
    w_max: f64,
    raw: f64,
    oropt: f64,
    greedy: f64,
}

fn greedy_rows() -> Vec<GreedyRow> {
    let path = ["greedy_counterexample/greedy_counterexample_full_RESULTS.txt", "greedy_counterexample/greedy_counterexample_RESULTS.txt"]
        .into_iter()
        .find(|p| fs::metadata(p).is_ok())
        .expect("run ./reproduce.sh first");
    let mut rows = Vec::new();
    for line in fs::read_to_string(path).unwrap().lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() >= 13 && t[0].starts_with('(') && t[1].parse::<usize>().is_ok() {
            let f = |i: usize| t[i].parse::<f64>().unwrap();
            rows.push(GreedyRow { name: t[0].to_string(), ub: f(4), w: f(5), w_max: f(6), raw: f(7), oropt: f(8), greedy: f(9) });
        }
    }
    rows
}

/// Figure 1: ratio to the optimum across the Greedy counterexample family.
fn fig_greedy(rows: &[GreedyRow]) -> String {
    let h = 330.0;
    let (x0, x1, y0, y1) = (56.0, 560.0, 280.0, 30.0);
    let (lo, hi) = (0.9, 2.2);
    let ys = |v: f64| y0 + (v - lo) / (hi - lo) * (y1 - y0);
    let xs = |i: usize| x0 + 30.0 + i as f64 * (x1 - x0 - 60.0) / (rows.len() - 1).max(1) as f64;
    let mut s = open(h, "Ratio to the optimum on the Greedy counterexample family");
    for k in 0..=6 {
        let v = 1.0 + 0.2 * k as f64;
        writeln!(s, "<line class=\"grid\" x1=\"{}\" x2=\"{}\" y1=\"{:.1}\" y2=\"{:.1}\"/>", x0, x1, ys(v), ys(v)).unwrap();
        text(&mut s, x0 - 8.0, ys(v) + 4.0, "end", "", None, &format!("{:.1}x", v));
    }
    writeln!(s, "<line class=\"ref\" x1=\"{}\" x2=\"{}\" y1=\"{:.1}\" y2=\"{:.1}\"/>", x0, x1, ys(2.0), ys(2.0)).unwrap();
    for (i, r) in rows.iter().enumerate() {
        text(&mut s, xs(i), y0 + 18.0, "middle", "k", None, &r.name);
    }
    text(&mut s, (x0 + x1) / 2.0, y0 + 38.0, "middle", "", None, "instance (r, P), 5r strings each");
    let opt = |r: &GreedyRow| r.ub.min(r.oropt);
    let series: [(&str, &str, Box<dyn Fn(&GreedyRow) -> f64>); 3] = [
        ("Greedy", ORANGE, Box::new(|r| r.greedy / opt(r))),
        ("2-approximation, raw", MUTE, Box::new(|r| r.raw / opt(r))),
        ("after trim + Or-Opt", BLUE, Box::new(|r| r.oropt / opt(r))),
    ];
    let last = rows.last().unwrap();
    let mut ends: Vec<(f64, String, &str)> = Vec::new();
    for (name, color, f) in series.iter() {
        let pts: Vec<(f64, f64)> = rows.iter().enumerate().map(|(i, r)| (xs(i), ys(f(r)))).collect();
        polyline(&mut s, &pts, color, name);
        ends.push((pts.last().unwrap().1 + 4.0, format!("{:.3}x {}", f(last), name), color));
    }
    // End labels: keep at least 17px apart, pushing upward from the bottom.
    ends.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut limit = f64::INFINITY;
    for (y, label, color) in ends.iter() {
        let yy = y.min(limit);
        limit = yy - 17.0;
        text(&mut s, x1 - 16.0, yy, "start", "b", Some(color), label);
    }
    text(&mut s, x0 + 6.0, ys(2.0) - 6.0, "start", "k", None, "2x: the guarantee");
    s.push_str("</svg>\n");
    s
}

/// Figure 2: where the bounds and outputs fall on one instance.
fn fig_sandwich(r: &GreedyRow) -> String {
    let h = 190.0;
    let (x0, x1) = (30.0, 730.0);
    let lo = (r.w * 0.94 / 100.0).floor() * 100.0;
    let hi = (r.greedy * 1.02 / 100.0).ceil() * 100.0;
    let xs = |v: f64| x0 + (v - lo) / (hi - lo) * (x1 - x0);
    let y = 96.0;
    let mut s = open(h, "Lower bounds, optimum and outputs on one counterexample instance");
    // The interval the paper's guarantee allows: [W, 2W].
    writeln!(s, "<rect x=\"{:.1}\" y=\"{}\" width=\"{:.1}\" height=\"12\" fill=\"{}\" opacity=\"0.13\"/>", xs(r.w), y - 6.0, xs(2.0 * r.w) - xs(r.w), BLUE).unwrap();
    writeln!(s, "<line x1=\"{}\" x2=\"{}\" y1=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>", x0, x1, y, y, INK).unwrap();
    let opt_certified = r.oropt == r.w_max;
    let mid = if opt_certified { format!("W_max = OPT = output  {}", r.oropt) } else { format!("W_max {}", r.w_max) };
    let marks: Vec<(f64, String, &str, bool)> = vec![
        (r.w, format!("W  {}", r.w), MUTE, true),
        (r.w_max, mid, BLUE, false),
        (r.raw, format!("raw 2-approx  {}", r.raw), MUTE, true),
        (2.0 * r.w, format!("2W  {}", 2.0 * r.w), MUTE, false),
        (r.greedy, format!("Greedy  {}", r.greedy), ORANGE, true),
    ];
    for (v, label, color, above) in &marks {
        let x = xs(*v);
        let (ya, yt) = if *above { (y - 30.0, y - 36.0) } else { (y + 30.0, y + 44.0) };
        writeln!(s, "<line x1=\"{:.1}\" x2=\"{:.1}\" y1=\"{}\" y2=\"{}\" stroke=\"{}\" stroke-width=\"1.5\"/>", x, x, y, ya, color).unwrap();
        writeln!(s, "<circle cx=\"{:.1}\" cy=\"{}\" r=\"4.5\" fill=\"{}\" stroke=\"#fff\" stroke-width=\"2\"/>", x, y, color).unwrap();
        let anchor = if x > x1 - 90.0 { "end" } else if x < x0 + 60.0 { "start" } else { "middle" };
        let off = if *label == marks[2].1 { 62.0 } else { 0.0 };
        text(&mut s, x + off, yt, anchor, "b", Some(if *color == MUTE { "#0b0b0b" } else { color }), label);
    }
    text(&mut s, (xs(r.raw) + xs(2.0 * r.w)) / 2.0 + 20.0, y - 14.0, "middle", "", None, "the paper's guarantee allows anything in this band");
    text(&mut s, x0, h - 12.0, "start", "", None, &format!("length in characters, instance {}", r.name));
    s.push_str("</svg>\n");
    s
}

/// Figure 3: how often each method is exactly optimal on the 1,000 small instances.
fn fig_exact() -> String {
    let src = fs::read_to_string("exact_dp/exact_dp_RESULTS.txt").expect("run ./reproduce.sh first");
    let count = |prefix: &str| -> f64 {
        let line = src.lines().find(|l| l.trim_start().starts_with(prefix)).unwrap();
        let t: Vec<&str> = line.split_whitespace().collect();
        let i = t.iter().rposition(|x| *x == "of").unwrap();
        t[i - 1].parse().unwrap()
    };
    let total: f64 = src.lines().find(|l| l.starts_with("instances checked")).unwrap().split_whitespace().last().unwrap().parse().unwrap();
    let bars = [
        ("2-approximation, raw", count("raw 2-approximation"), MUTE, "optimal"),
        ("Greedy", count("Greedy"), ORANGE, "optimal"),
        ("after trim + Or-Opt", count("oropt(trim)"), BLUE, "optimal"),
        ("... and proven optimal", count("certified optimal"), INK, "certified by W_max alone"),
    ];
    let h = 40.0 + bars.len() as f64 * 34.0;
    let (x0, x1) = (200.0, 600.0);
    let mut s = open(h, "Share of small instances solved optimally");
    for (i, (name, v, color, note)) in bars.iter().enumerate() {
        let y = 14.0 + i as f64 * 34.0;
        text(&mut s, x0 - 10.0, y + 15.0, "end", "k", None, name);
        writeln!(s, "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"22\" fill=\"#f1f0ec\"/>", x0, y, x1 - x0).unwrap();
        writeln!(s, "<rect x=\"{}\" y=\"{}\" width=\"{:.1}\" height=\"22\" fill=\"{}\"/>", x0, y, (x1 - x0) * v / total, color).unwrap();
        text(&mut s, x1 + 10.0, y + 15.0, "start", "b", None, &format!("{:.1}%", 100.0 * v / total));
        text(&mut s, x1 + 66.0, y + 15.0, "start", "", None, note);
    }
    text(&mut s, x0, h - 8.0, "start", "", None, &format!("{} instances, optimum from an exact solver", total));
    s.push_str("</svg>\n");
    s
}

/// Figure 4: distance to the lower bound on shotgun reads, by genome size.
fn fig_dna() -> String {
    let src = fs::read_to_string("dna_shotgun/dna_shotgun_RESULTS.txt").expect("run ./reproduce.sh first");
    let rows: Vec<Vec<f64>> = src
        .lines()
        .filter_map(|l| {
            let t: Vec<f64> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if t.len() == 10 && l.split_whitespace().count() == 10 { Some(t) } else { None }
        })
        .collect();
    let h = 300.0;
    let (x0, x1, y0, y1) = (56.0, 540.0, 250.0, 24.0);
    let (lo, hi) = (1.0, 1.14);
    let ys = |v: f64| y0 + (v - lo) / (hi - lo) * (y1 - y0);
    let xs = |i: usize| x0 + 30.0 + i as f64 * (x1 - x0 - 60.0) / (rows.len() - 1) as f64;
    let mut s = open(h, "Output length over the lower bound on synthetic shotgun reads");
    for k in 0..=7 {
        let v = 1.0 + 0.02 * k as f64;
        writeln!(s, "<line class=\"grid\" x1=\"{}\" x2=\"{}\" y1=\"{:.1}\" y2=\"{:.1}\"/>", x0, x1, ys(v), ys(v)).unwrap();
        text(&mut s, x0 - 8.0, ys(v) + 4.0, "end", "", None, &format!("{:.2}x", v));
    }
    for (i, r) in rows.iter().enumerate() {
        text(&mut s, xs(i), y0 + 18.0, "middle", "k", None, &format!("{}", r[0]));
    }
    text(&mut s, (x0 + x1) / 2.0, y0 + 38.0, "middle", "", None, "genome length (reads grow from 35 to 600)");
    let n = rows.len() - 1;
    let mut ends: Vec<(f64, &str, &str, f64)> = Vec::new();
    for (name, color, col) in [("2-approximation, raw", MUTE, 6usize), ("Greedy", ORANGE, 9), ("after trim + Or-Opt", BLUE, 8)] {
        let pts: Vec<(f64, f64)> = rows.iter().enumerate().map(|(i, r)| (xs(i), ys(r[col]))).collect();
        polyline(&mut s, &pts, color, name);
        ends.push((pts[n].1, name, color, rows[n][col]));
    }
    // End labels, spread so they do not collide.
    ends.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let base = ends[0].0.min(y0 - 16.0 * ends.len() as f64);
    for (i, (_, name, color, v)) in ends.iter().enumerate() {
        text(&mut s, xs(n) + 14.0, base + 16.0 * i as f64, "start", "b", Some(color), &format!("{:.4}x {}", v, name));
    }
    s.push_str("</svg>\n");
    s
}

fn main() {
    let rows = greedy_rows();
    let pick = rows.iter().find(|r| r.name == "(6,21)").unwrap_or(&rows[rows.len() - 1]);
    for (name, svg) in [
        ("figures/greedy_family.svg", fig_greedy(&rows)),
        ("figures/certificate.svg", fig_sandwich(pick)),
        ("figures/exact_optimal.svg", fig_exact()),
        ("figures/dna_shotgun.svg", fig_dna()),
    ] {
        fs::write(name, svg).unwrap();
        println!("wrote {}", name);
    }
}
