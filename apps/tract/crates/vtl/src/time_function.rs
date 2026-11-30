// Port of TimeFunction.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).

use std::fmt::Write;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    pub time: f64,
    pub value: f64,
}

/// A time function defined by a set of time-value nodes, linearly interpolated between them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimeFunction {
    nodes: Vec<Node>,
}

impl TimeFunction {
    /// Creates an empty node list.
    pub fn new() -> Self {
        TimeFunction { nodes: Vec::new() }
    }

    /// setNodes(const Node n[], const int numNodes).
    pub fn set_nodes_array(&mut self, n: &[Node], num_nodes: i32) -> bool {
        let mut temp = Vec::new();
        for i in 0..num_nodes.max(0) as usize {
            temp.push(n[i]);
        }
        self.set_nodes(temp)
    }

    /// Sets the given node list. If it is not a valid list (times not ascending), the current
    /// node list is cleared.
    pub fn set_nodes(&mut self, n: Vec<Node>) -> bool {
        self.nodes = n;

        let mut ok = true;
        for i in 1..self.nodes.len() {
            if self.nodes[i].time < self.nodes[i - 1].time {
                ok = false;
                break;
            }
        }

        if !ok {
            self.nodes.clear();
            println!("ERROR: Invalid node list for time function!");
        }

        ok
    }

    /// The time-value pairs of the current node list.
    pub fn get_nodes(&self) -> Vec<Node> {
        self.nodes.clone()
    }

    pub fn get_value(&self, t: f64) -> f64 {
        let nodes = &self.nodes;
        if nodes.is_empty() {
            return 0.0;
        }

        if nodes.len() < 2 {
            return nodes[0].value;
        }

        if t < nodes[0].time {
            return nodes[0].value;
        }

        if t >= nodes[nodes.len() - 1].time {
            return nodes[nodes.len() - 1].value;
        }

        // Find the two nodes of the interval where t lies.
        let n = nodes.len() as i32;
        let mut left_index = 0i32;
        let mut right_index = n - 1;

        while right_index - left_index > 1 {
            let center_index = left_index + (right_index - left_index) / 2;
            if nodes[center_index as usize].time < t {
                left_index = center_index;
            } else {
                right_index = center_index;
            }
        }

        // Linear interpolation between leftIndex and rightIndex.
        let (l, r) = (nodes[left_index as usize], nodes[right_index as usize]);
        const EPSILON: f64 = 0.000000001;
        let mut deno = r.time - l.time;
        if deno < EPSILON {
            deno = EPSILON;
        }

        let a = (t - l.time) / deno;
        l.value + a * (r.value - l.value)
    }

    /// The unit test (TimeFunction::test()): prints test_text().
    pub fn test() {
        print!("{}", TimeFunction::test_text());
    }

    /// What TimeFunction::test() prints.
    pub fn test_text() -> String {
        let mut out = String::new();
        out.push_str("\nTimeFunction unit test\n");
        out.push_str("======================\n");

        let mut func = TimeFunction::new();
        let n = [
            Node { time: -1.0, value: -1.0 },
            Node { time: 1.0, value: 1.0 },
            Node { time: 2.0, value: -2.0 },
        ];
        func.set_nodes_array(&n, 3);

        let no = func.get_nodes();
        for (i, node) in no.iter().enumerate() {
            writeln!(out, "i={}: ({:.6} {:.6})", i, node.time, node.value).unwrap();
        }

        for x in [-1.01, -1.0, -0.9, 0.0, 1.5, 2.5] {
            writeln!(out, "f({:.6}) = {:.6}", x, func.get_value(x)).unwrap();
        }

        out.push('\n');
        out
    }
}
