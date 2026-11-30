// Port of Splines.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// Spline3D is a C++ base class with virtual getPoint() and getTangent(); LineStrip3D and
// BezierCurve3D override getPoint(). Here the data of the base class is the struct `Spline3D`,
// and the virtual interface is the trait `Spline3DCurve`, implemented by all three, so that
// getTangent(), getUniformParam() and getIntersection() call the getPoint() of the actual curve
// as in the C++. LineStrip3D and BezierCurve3D deref to their Spline3D for the non-virtual
// methods (setPoints, addPoint, getControlPoint, ...).
// A C++ NULL pointer argument is `None`.

use crate::geometry::{scalar_product_3d, Point2D, Point3D};
use std::ops::{Deref, DerefMut};

pub const MAX_SPLINE_POINTS: i32 = 256;
pub const MAX_SPLINE_SEGMENTS: i32 = MAX_SPLINE_POINTS - 1;

const MAX: usize = MAX_SPLINE_POINTS as usize;

/// `(int)x` as the x86-64 C++ build computes it (cvttsd2si): a value outside the int range, or
/// NaN, gives INT_MIN, where Rust's `as i32` would saturate.
fn cpp_int(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

// ----------------------------------------------------------------------------
// Base class for the 3D splines with multiple control points.
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Spline3D {
    pub(crate) p: [Point3D; MAX], // control points
    pub(crate) w: [f64; MAX],     // weights
    pub(crate) num_points: i32,
    pub(crate) points_changed: bool,
}

impl Default for Spline3D {
    fn default() -> Self {
        Spline3D::new()
    }
}

impl Spline3D {
    pub fn new() -> Self {
        let mut s = Spline3D { p: [Point3D::default(); MAX], w: [0.0; MAX], num_points: 0, points_changed: false };
        s.set_points(0, None);
        s
    }

    pub fn with_points(new_num_points: i32, points: Option<&[Point3D]>) -> Self {
        let mut s = Spline3D::new();
        s.set_points(new_num_points, points);
        s
    }

    pub fn with_points_weighted(new_num_points: i32, points: Option<&[Point3D]>, weights: Option<&[f64]>) -> Self {
        let mut s = Spline3D::new();
        s.set_points_weighted(new_num_points, points, weights);
        s
    }

    /// Sets the number of control points and inits them with zeros.
    pub fn reset(&mut self, new_num_points: i32) {
        self.num_points = new_num_points;
        if self.num_points > MAX_SPLINE_POINTS {
            self.num_points = MAX_SPLINE_POINTS;
        }
        if self.num_points < 0 {
            self.num_points = 0;
        }

        for i in 0..self.num_points as usize {
            self.p[i].set(0.0, 0.0, 0.0);
            self.w[i] = 1.0; // default weight
        }
        self.points_changed = true;
    }

    /// Sets the number of control points and inits them (setPoints(n, points)).
    pub fn set_points(&mut self, new_num_points: i32, points: Option<&[Point3D]>) {
        self.num_points = new_num_points;
        if self.num_points > MAX_SPLINE_POINTS {
            self.num_points = MAX_SPLINE_POINTS;
        }
        if (self.num_points < 0) || points.is_none() {
            self.num_points = 0;
        }

        if let Some(points) = points {
            for i in 0..self.num_points as usize {
                self.p[i] = points[i];
                self.w[i] = 1.0; // default weight
            }
        }
        self.points_changed = true;
    }

    /// setPoints(n, points, weights).
    pub fn set_points_weighted(&mut self, new_num_points: i32, points: Option<&[Point3D]>, weights: Option<&[f64]>) {
        self.num_points = new_num_points;
        if self.num_points > MAX_SPLINE_POINTS {
            self.num_points = MAX_SPLINE_POINTS;
        }
        if (self.num_points < 0) || points.is_none() || weights.is_none() {
            self.num_points = 0;
        }

        if let (Some(points), Some(weights)) = (points, weights) {
            for i in 0..self.num_points as usize {
                self.p[i] = points[i];
                self.w[i] = weights[i];
            }
        }
        self.points_changed = true;
    }

    pub fn set_point(&mut self, index: i32, point: Point3D, weight: f64) {
        if (index < 0) || (index >= self.num_points) {
            return;
        }

        self.p[index as usize] = point;
        self.w[index as usize] = weight;
        self.points_changed = true;
    }

    /// Adds a control point to the end of the list.
    pub fn add_point(&mut self, point: Point3D, weight: f64) {
        if self.num_points >= MAX_SPLINE_POINTS {
            return;
        }

        self.p[self.num_points as usize] = point;
        self.w[self.num_points as usize] = weight;

        self.num_points += 1;
        self.points_changed = true;
    }

    /// getControlPoint(index).
    pub fn get_control_point(&self, index: i32) -> Point3D {
        if (index < 0) || (index >= self.num_points) {
            Point3D::new(0.0, 0.0, 0.0)
        } else {
            self.p[index as usize]
        }
    }

    /// getControlPoint(index, weight): the point and its weight.
    pub fn get_control_point_weighted(&self, index: i32) -> (Point3D, f64) {
        if (index < 0) || (index >= self.num_points) {
            (Point3D::new(0.0, 0.0, 0.0), 1.0)
        } else {
            (self.p[index as usize], self.w[index as usize])
        }
    }

    pub fn get_num_points(&self) -> i32 {
        self.num_points
    }

    /// Spline3D::getPoint: the point at the relative position t in [0..1], piecewise linear.
    fn base_get_point(&self, t: f64) -> Point3D {
        if self.num_points < 2 {
            return Point3D::new(0.0, 0.0, 0.0);
        }

        // Find the right segment.
        let num_segments = self.num_points - 1;
        let mut segment = cpp_int(t * (num_segments as f64));

        if segment < 0 {
            segment = 0;
        }
        if segment >= num_segments {
            segment = num_segments - 1;
        }

        let delta_t = 1.0 / num_segments as f64;
        let mut u = (t - segment as f64 * delta_t) / delta_t; // local parameter for the segment

        if u < 0.0 {
            u = 0.0;
        }
        if u > 1.0 {
            u = 1.0;
        }

        let u1 = 1.0 - u;

        self.p[segment as usize] * u1 + self.p[segment as usize + 1] * u
    }
}

/// The virtual interface of Spline3D: getPoint() and getTangent() are virtual in the C++, and
/// getUniformParam() and getIntersection() call them.
pub trait Spline3DCurve {
    fn spline(&self) -> &Spline3D;
    fn spline_mut(&mut self) -> &mut Spline3D;

    /// The point at the relative position t in [0..1].
    fn get_point(&mut self, t: f64) -> Point3D;

    /// The tangent at the curve parameter t.
    fn get_tangent(&mut self, t: f64) -> Point3D {
        const DELTA: f64 = 0.000001;
        (self.get_point(t + 0.5 * DELTA) - self.get_point(t - 0.5 * DELTA)) / DELTA
    }

    /// For 0 <= t <= 1, the ratio of the curve length up to the position sought and the total
    /// length, returns the curve parameter u for getPoint() or getTangent().
    fn get_uniform_param(&mut self, mut t: f64) -> f64 {
        const EPSILON: f64 = 0.000001;
        const N: usize = 100;
        let mut p = [Point3D::default(); N];
        let mut s = [0.0; N];
        let mut pos = [0.0; N];

        // N points on the curve at non-uniform distances.
        for i in 0..N {
            s[i] = i as f64 / (N - 1) as f64;
            p[i] = self.get_point(s[i]);
            if i == 0 {
                pos[i] = 0.0;
            } else {
                pos[i] = pos[i - 1] + (p[i] - p[i - 1]).magnitude();
            }
        }

        // Normalize all positions to the total length.
        let mut l = pos[N - 1];
        if l < EPSILON {
            l = EPSILON;
        }

        for x in pos.iter_mut() {
            *x /= l;
        }

        // Between which two positions does t fall?
        if t < 0.0 {
            t = 0.0;
        }
        if t > 1.0 {
            t = 1.0;
        }

        let mut k: i32 = -1;
        let mut ratio = 0.0;

        for i in 0..N - 1 {
            if (t >= pos[i]) && (t <= pos[i + 1]) {
                k = i as i32;
                l = pos[i + 1] - pos[i];
                if l < EPSILON {
                    l = EPSILON;
                }
                ratio = (t - pos[i]) / l;
            }
        }

        if k == -1 {
            if t < 0.5 {
                k = 0;
                ratio = 0.0;
            } else {
                k = N as i32 - 2;
                ratio = 1.0;
            }
        }

        let k = k as usize;
        s[k] + ratio * (s[k + 1] - s[k])
    }

    /// The curve parameter of the intersection of this curve with the plane through planePoint
    /// with the normal planeNormal that is closest to planePoint, or -1 if there is none.
    fn get_intersection(&mut self, plane_point: Point3D, plane_normal: Point3D, t_min: f64, t_max: f64) -> f64 {
        const NUM_VERTICES: usize = 16;
        let mut dot_product = [0.0; NUM_VERTICES];
        let mut vertex_t = [0.0; NUM_VERTICES];
        let mut q = [Point3D::default(); NUM_VERTICES];

        if self.spline().num_points < 2 {
            return -1.0;
        }

        // NUM_VERTICES equidistant points on the curve between tMin and tMax, and on which side
        // of the plane each is.
        for i in 0..NUM_VERTICES {
            vertex_t[i] = t_min + (t_max - t_min) * (i as f64) / ((NUM_VERTICES - 1) as f64);
            q[i] = self.get_point(vertex_t[i]);
            dot_product[i] = scalar_product_3d(&plane_normal, &(q[i] - plane_point));
        }

        // Are two neighbouring points on different sides of the plane?
        let mut min_dist = -1.0;
        let mut k: i32 = -1;

        for i in 0..NUM_VERTICES - 1 {
            if ((dot_product[i] >= 0.0) && (dot_product[i + 1] <= 0.0))
                || ((dot_product[i] <= 0.0) && (dot_product[i + 1] >= 0.0))
            {
                let c = (q[i] + q[i + 1]) * 0.5 - plane_point;
                let d = c.x * c.x + c.y * c.y + c.z * c.z;

                if (min_dist < 0.0) || (d < min_dist) {
                    k = i as i32;
                    min_dist = d;
                }
            }
        }

        if k != -1 {
            let k = k as usize;
            if t_max - t_min < 0.0001 {
                // The subdivision is fine enough.
                return 0.5 * (vertex_t[k] + vertex_t[k + 1]);
            } else {
                // Subdivide the found segment further.
                return self.get_intersection(plane_point, plane_normal, vertex_t[k], vertex_t[k + 1]);
            }
        }

        -1.0
    }
}

impl Spline3DCurve for Spline3D {
    fn spline(&self) -> &Spline3D {
        self
    }
    fn spline_mut(&mut self) -> &mut Spline3D {
        self
    }
    fn get_point(&mut self, t: f64) -> Point3D {
        self.base_get_point(t)
    }
}

// ----------------------------------------------------------------------------
// A simple piecewise linear interpolation of control points in 2D.
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LineStrip2D {
    p: [Point2D; MAX],  // control points
    pos: [f64; MAX],    // 0 <= pos[i] <= 1
    num_points: i32,
    points_changed: bool,
}

impl Default for LineStrip2D {
    fn default() -> Self {
        LineStrip2D::new()
    }
}

impl LineStrip2D {
    pub fn new() -> Self {
        let mut s = LineStrip2D { p: [Point2D::default(); MAX], pos: [0.0; MAX], num_points: 0, points_changed: false };
        s.reset(0);
        s
    }

    pub fn with_points(new_num_points: i32, points: Option<&[Point2D]>) -> Self {
        let mut s = LineStrip2D { p: [Point2D::default(); MAX], pos: [0.0; MAX], num_points: 0, points_changed: false };
        s.set_points(new_num_points, points);
        s
    }

    pub fn reset(&mut self, new_num_points: i32) {
        self.num_points = new_num_points;
        if self.num_points > MAX_SPLINE_POINTS {
            self.num_points = MAX_SPLINE_POINTS;
        }
        if self.num_points < 0 {
            self.num_points = 0;
        }

        for i in 0..self.num_points as usize {
            self.p[i].set(0.0, 0.0);
        }
        self.points_changed = true;
    }

    pub fn set_points(&mut self, new_num_points: i32, points: Option<&[Point2D]>) {
        self.num_points = new_num_points;
        if self.num_points > MAX_SPLINE_POINTS {
            self.num_points = MAX_SPLINE_POINTS;
        }
        if (self.num_points < 0) || points.is_none() {
            self.num_points = 0;
        }

        if let Some(points) = points {
            for i in 0..self.num_points as usize {
                self.p[i] = points[i];
            }
        }
        self.points_changed = true;
    }

    pub fn set_point(&mut self, index: i32, point: Point2D) {
        if (index < 0) || (index >= self.num_points) {
            return;
        }
        self.p[index as usize] = point;
        self.points_changed = true;
    }

    /// Adds a new control point to the end of the list.
    pub fn add_point(&mut self, point: Point2D) {
        if self.num_points >= MAX_SPLINE_POINTS {
            return;
        }

        self.p[self.num_points as usize] = point;
        self.num_points += 1;
        self.points_changed = true;
    }

    /// Deletes the control point at the end of the list.
    pub fn del_point(&mut self) {
        if self.num_points > 0 {
            self.num_points -= 1;
        }
    }

    pub fn get_control_point(&self, index: i32) -> Point2D {
        if (index < 0) || (index >= self.num_points) {
            Point2D::new(0.0, 0.0)
        } else {
            self.p[index as usize]
        }
    }

    /// The point at the curve position t in [0..1].
    pub fn get_point(&mut self, mut t: f64) -> Point2D {
        if self.points_changed {
            self.calculate_params();
        }

        if self.num_points < 1 {
            return Point2D::new(0.0, 0.0);
        }
        if self.num_points == 1 {
            return self.p[0];
        }
        if t < 0.0 {
            t = 0.0;
        }
        if t > 1.0 {
            t = 1.0;
        }

        const EPSILON: f64 = 0.000001;
        let mut ratio = 0.0;
        let mut k: i32 = -1;

        for i in 0..(self.num_points - 1) as usize {
            if (t >= self.pos[i] - EPSILON) && (t <= self.pos[i + 1] + EPSILON) {
                k = i as i32;
                let mut length = self.pos[i + 1] - self.pos[i];
                if length < EPSILON {
                    length = EPSILON;
                }
                ratio = (t - self.pos[i]) / length;
            }
        }

        if k == -1 {
            return Point2D::new(0.0, 0.0);
        }
        let k = k as usize;
        self.p[k] + ratio * (self.p[k + 1] - self.p[k])
    }

    /// The function value y when the line strip is taken as a function y = f(x).
    pub fn get_function_value(&self, x: f64) -> f64 {
        if self.num_points < 1 {
            return 0.0;
        }
        if self.num_points == 1 {
            return self.p[0].y;
        }

        const EPSILON: f64 = 0.000001;
        let mut result = 0.0;
        let p = &self.p;

        for i in 0..(self.num_points - 1) as usize {
            if (x >= p[i].x - EPSILON) && (x <= p[i + 1].x + EPSILON) {
                let mut length = p[i + 1].x - p[i].x;
                if length < EPSILON {
                    length = EPSILON;
                }
                result = p[i].y + (p[i + 1].y - p[i].y) * (x - p[i].x) / length;
            }
        }

        result
    }

    /// The tangent at the curve parameter t in [0..1].
    pub fn get_tangent(&mut self, t: f64) -> Point2D {
        const DELTA: f64 = 0.000001;
        (self.get_point(t + 0.5 * DELTA) - self.get_point(t - 0.5 * DELTA)) / DELTA
    }

    /// The curve parameter t in [0..1] of the given control point.
    pub fn get_curve_param(&mut self, mut index: i32) -> f64 {
        if self.points_changed {
            self.calculate_params();
        }
        if index < 0 {
            index = 0;
        }
        if index > self.num_points - 1 {
            index = self.num_points - 1;
        }

        // C++: with no points, index is -1 and pos[-1] is read (undefined); here it is 0.
        if index < 0 {
            return 0.0;
        }
        self.pos[index as usize]
    }

    /// The intersection of the line Q + t*v with this line strip: (found, t, point). Of several
    /// intersections, the one closest to Q is returned.
    pub fn get_closest_intersection(&self, q: Point2D, v: Point2D) -> (bool, f64, Point2D) {
        const EPSILON: f64 = 0.000001;

        // A unit normal vector, perpendicular to v (turned 90 degrees to the left).
        let mut n = Point2D::new(-v.y, v.x);
        n.normalize();

        // The points at distance EPSILON left and right of the line Q + t*v at Q.
        let p_left = q + EPSILON * n;
        let p_right = q - EPSILON * n;

        // Go through all points of the strip and check whether they are left, right, or within
        // the EPSILON neighbourhood of the line.
        let mut ok = false;
        let mut t = 1000000.0;
        let mut intersection = Point2D::new(0.0, 0.0);

        let p = &self.p;
        let mut old_section = 0;

        for i in 0..self.num_points.max(0) as usize {
            let mut section = 0; // within the EPSILON neighbourhood

            let mut w = p[i] - p_left;
            let mut d = w.x * v.y - w.y * v.x;
            if d < 0.0 {
                section = -1;
            }

            w = p[i] - p_right;
            d = w.x * v.y - w.y * v.x;
            if d > 0.0 {
                section = 1;
            }

            // An intersection is possible.
            if (i > 0) && (((section >= 0) && (old_section <= 0)) || ((section <= 0) && (old_section >= 0))) {
                let r = q - p[i - 1];
                w = p[i] - p[i - 1];

                let denominator = v.x * w.y - v.y * w.x;
                if denominator != 0.0 {
                    let s = (v.x * r.y - r.x * v.y) / denominator;
                    if (s >= -EPSILON) && (s <= 1.0 + EPSILON) {
                        d = (w.x * r.y - r.x * w.y) / denominator;

                        // Is the new intersection closer to Q than an old one?
                        if d.abs() < f64::abs(t) {
                            t = d;
                            intersection = q + t * v;
                            ok = true;
                        }
                    }
                }
            }

            old_section = section;
        }

        (ok, t, intersection)
    }

    /// As get_closest_intersection, but of several intersections, the first one in the order
    /// of the control points is returned.
    pub fn get_first_intersection(&self, q: Point2D, v: Point2D) -> (bool, f64, Point2D) {
        const EPSILON: f64 = 0.000001;

        let mut n = Point2D::new(-v.y, v.x);
        n.normalize();

        let p_left = q + EPSILON * n;
        let p_right = q - EPSILON * n;

        let mut ok = false;
        let mut t = 1000000.0;
        let mut intersection = Point2D::new(0.0, 0.0);

        let p = &self.p;
        let mut old_section = 0;

        let mut i = 0usize;
        while (i < self.num_points.max(0) as usize) && !ok {
            let mut section = 0;

            let mut w = p[i] - p_left;
            let mut d = w.x * v.y - w.y * v.x;
            if d < 0.0 {
                section = -1;
            }

            w = p[i] - p_right;
            d = w.x * v.y - w.y * v.x;
            if d > 0.0 {
                section = 1;
            }

            if (i > 0) && (((section >= 0) && (old_section <= 0)) || ((section <= 0) && (old_section >= 0))) {
                let r = q - p[i - 1];
                w = p[i] - p[i - 1];

                let denominator = v.x * w.y - v.y * w.x;
                if denominator != 0.0 {
                    let s = (v.x * r.y - r.x * v.y) / denominator;
                    if (s >= -EPSILON) && (s <= 1.0 + EPSILON) {
                        t = (w.x * r.y - r.x * w.y) / denominator;
                        intersection = q + t * v;
                        ok = true;
                    }
                }
            }

            old_section = section;
            i += 1;
        }

        (ok, t, intersection)
    }

    /// As get_closest_intersection, but of several intersections, the one expected for an
    /// intersection with one of the vocal tract contours is returned.
    pub fn get_special_intersection(&self, q: Point2D, v: Point2D) -> (bool, f64, Point2D) {
        const EPSILON: f64 = 0.000001;

        let mut n = Point2D::new(-v.y, v.x);
        n.normalize();

        let p_left = q + EPSILON * n;
        let p_right = q - EPSILON * n;

        let mut ok = false;
        let mut t = 1000000.0;
        let mut intersection = Point2D::new(0.0, 0.0);

        let p = &self.p;
        let mut old_section = 0;

        for i in 0..self.num_points.max(0) as usize {
            let mut section = 0;

            let mut w = p[i] - p_left;
            let mut d = w.x * v.y - w.y * v.x;
            if d < 0.0 {
                section = -1;
            }

            w = p[i] - p_right;
            d = w.x * v.y - w.y * v.x;
            if d > 0.0 {
                section = 1;
            }

            if (i > 0) && (section >= 0) && (old_section <= 0) {
                let r = q - p[i - 1];
                w = p[i] - p[i - 1];

                let denominator = v.x * w.y - v.y * w.x;
                if denominator != 0.0 {
                    let s = (v.x * r.y - r.x * v.y) / denominator;
                    if (s >= -EPSILON) && (s <= 1.0 + EPSILON) {
                        d = (w.x * r.y - r.x * w.y) / denominator;

                        if !ok || ((d >= 0.0) && (d < t)) || ((d <= 0.0) && (d > t)) {
                            t = d;
                            intersection = q + t * v;
                            ok = true;
                        }
                    }
                }
            }

            old_section = section;
        }

        (ok, t, intersection)
    }

    pub fn get_num_points(&self) -> i32 {
        self.num_points
    }

    /// The position of each control point relative to the total length of the curve.
    // C++: pointsChanged is never cleared, so this runs on every getPoint()/getCurveParam().
    fn calculate_params(&mut self) {
        if self.num_points < 1 {
            return;
        }
        let n = self.num_points as usize;

        self.pos[0] = 0.0;
        for i in 1..n {
            self.pos[i] = self.pos[i - 1] + (self.p[i] - self.p[i - 1]).magnitude();
        }

        let length = self.pos[n - 1];
        if length > 0.0 {
            for i in 1..n {
                self.pos[i] /= length;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// A simple piecewise linear interpolation of control points in 3D.
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LineStrip3D {
    spline: Spline3D,
    pos: [f64; MAX], // 0 <= pos[i] <= 1
}

impl Default for LineStrip3D {
    fn default() -> Self {
        LineStrip3D::new()
    }
}

impl Deref for LineStrip3D {
    type Target = Spline3D;
    fn deref(&self) -> &Spline3D {
        &self.spline
    }
}

impl DerefMut for LineStrip3D {
    fn deref_mut(&mut self) -> &mut Spline3D {
        &mut self.spline
    }
}

impl LineStrip3D {
    pub fn new() -> Self {
        LineStrip3D { spline: Spline3D::new(), pos: [0.0; MAX] }
    }

    pub fn with_points(new_num_points: i32, points: Option<&[Point3D]>) -> Self {
        LineStrip3D { spline: Spline3D::with_points(new_num_points, points), pos: [0.0; MAX] }
    }

    /// The normalized curve parameter of the point with the given index.
    pub fn get_curve_param(&mut self, mut index: i32) -> f64 {
        if self.spline.points_changed {
            self.calculate_params();
        }
        if index < 0 {
            index = 0;
        }
        if index > self.spline.num_points - 1 {
            index = self.spline.num_points - 1;
        }

        // C++: with no points, index is -1 and pos[-1] is read (undefined); here it is 0.
        if index < 0 {
            return 0.0;
        }
        self.pos[index as usize]
    }

    /// LineStrip3D::getIntersection(planePoint, planeNormal): the curve parameter of the
    /// intersection with the plane closest to planePoint (0 if there is none). It hides
    /// Spline3D::getIntersection(4 args) in the C++, as this inherent method does here.
    pub fn get_intersection(&mut self, plane_point: Point3D, plane_normal: Point3D) -> f64 {
        if self.spline.points_changed {
            self.calculate_params();
        }
        let num_points = self.spline.num_points;
        if num_points < 2 {
            return 0.0;
        }

        const EPSILON: f64 = 0.000001;
        let p = &self.spline.p;
        let mut result = 0.0;
        let mut min_dist = 1000000.0;

        for i in 0..(num_points - 1) as usize {
            // The first line segment is extended a little to the left.
            let mut p0 = p[i];

            if i == 0 {
                let mut v = p[i + 1] - p[i];
                let length = v.magnitude();
                if length > 0.0 {
                    v /= length;
                    p0 -= v * EPSILON;
                }
            }

            // The last line segment is extended a little to the right.
            let mut p1 = p[i + 1];

            if i + 1 == (num_points - 1) as usize {
                let mut v = p[i + 1] - p[i];
                let length = v.magnitude();
                if length > 0.0 {
                    v /= length;
                    p1 += v * EPSILON;
                }
            }

            // Are P0 and P1 on different sides of the plane?
            let d0 = scalar_product_3d(&(p0 - plane_point), &plane_normal);
            let d1 = scalar_product_3d(&(p1 - plane_point), &plane_normal);

            if ((d0 <= 0.0) && (d1 >= 0.0)) || ((d1 <= 0.0) && (d0 >= 0.0)) {
                let v = p1 - p0;
                let denominator = scalar_product_3d(&v, &plane_normal);
                if denominator != 0.0 {
                    let t = -scalar_product_3d(&(p0 - plane_point), &plane_normal) / denominator;
                    let q = p0 + t * v;
                    let dist = (q - plane_point).magnitude();
                    if dist < min_dist {
                        result = self.pos[i] + t * (self.pos[i + 1] - self.pos[i]);
                        min_dist = dist;
                    }
                }
            }
        }

        result
    }

    // C++: pointsChanged is never cleared, so this runs on every call that checks it.
    fn calculate_params(&mut self) {
        let num_points = self.spline.num_points;
        if num_points < 1 {
            return;
        }
        let n = num_points as usize;
        let p = &self.spline.p;

        self.pos[0] = 0.0;
        for i in 1..n {
            self.pos[i] = self.pos[i - 1] + (p[i] - p[i - 1]).magnitude();
        }

        let length = self.pos[n - 1];
        if length > 0.0 {
            for i in 1..n {
                self.pos[i] /= length;
            }
        }
    }
}

impl Spline3DCurve for LineStrip3D {
    fn spline(&self) -> &Spline3D {
        &self.spline
    }
    fn spline_mut(&mut self) -> &mut Spline3D {
        &mut self.spline
    }

    /// The point at the normalized position t.
    fn get_point(&mut self, mut t: f64) -> Point3D {
        if self.spline.points_changed {
            self.calculate_params();
        }

        let num_points = self.spline.num_points;
        let p = &self.spline.p;
        if num_points < 1 {
            return Point3D::new(0.0, 0.0, 0.0);
        }
        if num_points == 1 {
            return p[0];
        }
        if t < 0.0 {
            t = 0.0;
        }
        if t > 1.0 {
            t = 1.0;
        }

        const EPSILON: f64 = 0.000001;
        let mut ratio = 0.0;
        let mut k: i32 = -1;

        for i in 0..(num_points - 1) as usize {
            if (t >= self.pos[i] - EPSILON) && (t <= self.pos[i + 1] + EPSILON) {
                k = i as i32;
                let mut length = self.pos[i + 1] - self.pos[i];
                if length < EPSILON {
                    length = EPSILON;
                }
                ratio = (t - self.pos[i]) / length;
            }
        }

        if k == -1 {
            return Point3D::new(0.0, 0.0, 0.0);
        }
        let k = k as usize;
        p[k] + ratio * (p[k + 1] - p[k])
    }
}

// ----------------------------------------------------------------------------
// Rational (weighted) Bezier curves.
// ----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BezierCurve3D {
    spline: Spline3D,
    a: [Point3D; MAX], // coefficients of the numerator polynomial
    b: [f64; MAX],     // coefficients of the denominator polynomial
}

impl Default for BezierCurve3D {
    fn default() -> Self {
        BezierCurve3D::new()
    }
}

impl Deref for BezierCurve3D {
    type Target = Spline3D;
    fn deref(&self) -> &Spline3D {
        &self.spline
    }
}

impl DerefMut for BezierCurve3D {
    fn deref_mut(&mut self) -> &mut Spline3D {
        &mut self.spline
    }
}

impl BezierCurve3D {
    pub fn new() -> Self {
        BezierCurve3D { spline: Spline3D::new(), a: [Point3D::default(); MAX], b: [0.0; MAX] }
    }

    pub fn with_points(new_num_points: i32, points: Option<&[Point3D]>) -> Self {
        BezierCurve3D {
            spline: Spline3D::with_points(new_num_points, points),
            a: [Point3D::default(); MAX],
            b: [0.0; MAX],
        }
    }

    pub fn with_points_weighted(new_num_points: i32, points: Option<&[Point3D]>, weights: Option<&[f64]>) -> Self {
        BezierCurve3D {
            spline: Spline3D::with_points_weighted(new_num_points, points, weights),
            a: [Point3D::default(); MAX],
            b: [0.0; MAX],
        }
    }

    /// The coefficients of the powers of t of the Bernstein polynomial
    /// B_(k,n)(t) = (n over k)*t^k*(1-t)^(n-k), whose order is always n.
    fn get_bernstein_coeff(k: usize, n: usize, coeff: &mut [f64; MAX]) {
        let mut new_coeff = [0.0; MAX];

        // All coefficients are zero at first.
        for c in coeff.iter_mut().take(n + 1) {
            *c = 0.0;
        }

        // The term t^k makes the coefficient coeff[k] one.
        coeff[k] = 1.0;

        // Multiply (n-k) times with the term (1-t).
        for _ in 1..=(n - k) {
            for c in new_coeff.iter_mut().take(n + 1) {
                *c = 0.0;
            }

            // Each old coefficient adds two new ones by the multiplication with (1-t).
            for j in 0..=n {
                new_coeff[j] += coeff[j];
                if j + 1 < MAX {
                    new_coeff[j + 1] -= coeff[j];
                }
            }

            coeff[..=n].copy_from_slice(&new_coeff[..=n]);
        }

        // The binomial coefficient (n over k), multiplied with all coefficients.
        let mut numerator = 1.0;
        let mut denominator = 1.0;

        for j in 2..=n {
            numerator *= j as f64;
        }
        for j in 2..=k {
            denominator *= j as f64;
        }
        for j in 2..=(n - k) {
            denominator *= j as f64;
        }
        let f = numerator / denominator;

        for c in coeff.iter_mut().take(n + 1) {
            *c *= f;
        }
    }

    /// The coefficients A[] and B[] of the numerator and denominator polynomials, for the
    /// efficient calculation of the points on the curve.
    fn calculate_coeff(&mut self) {
        let mut coeff = [0.0; MAX];
        let num_points = self.spline.num_points;

        if num_points >= 1 {
            let n = (num_points - 1) as usize; // polynomial order and upper summation limit

            for j in 0..=n {
                self.a[j].x = 0.0;
                self.a[j].y = 0.0;
                self.a[j].z = 0.0;
                self.b[j] = 0.0;
            }

            for i in 0..=n {
                BezierCurve3D::get_bernstein_coeff(i, n, &mut coeff);

                // Add up the weighted Bernstein coefficients.
                for j in 0..=n {
                    self.a[j] += self.spline.w[i] * coeff[j] * self.spline.p[i];
                    self.b[j] += self.spline.w[i] * coeff[j];
                }
            }
        }

        self.spline.points_changed = false;
    }
}

impl Spline3DCurve for BezierCurve3D {
    fn spline(&self) -> &Spline3D {
        &self.spline
    }
    fn spline_mut(&mut self) -> &mut Spline3D {
        &mut self.spline
    }

    /// A point on the curve with 0 <= t <= 1.
    fn get_point(&mut self, t: f64) -> Point3D {
        if self.spline.points_changed {
            self.calculate_coeff();
        }

        let mut q = Point3D::new(0.0, 0.0, 0.0);
        if self.spline.num_points < 2 {
            return q;
        }

        let n = (self.spline.num_points - 1) as usize;
        let mut f = 1.0; // f = t^i
        let mut denominator = 0.0;

        for i in 0..=n {
            q += self.a[i] * f;
            denominator += self.b[i] * f;
            f *= t;
        }

        q /= denominator;
        q
    }
}
