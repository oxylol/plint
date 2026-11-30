// Port of Geometry.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// C++ out-parameters that every path assigns (t, ok, intersectionAngle) are returned as tuples.
// Overloads get the argument type in the name: getIntersection(Vector2D) is
// get_intersection_vector, getIntersection(Line2D) get_intersection_line2d, and so on.

use crate::constants::M_PI;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

// ----------------------------------------------------------------------------
// A 2D point.
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub fn new(x: f64, y: f64) -> Self {
        Point2D { x, y }
    }

    pub fn set(&mut self, x: f64, y: f64) {
        self.x = x;
        self.y = y;
    }

    pub fn is_right_from(&self, v: &Vector2D) -> bool {
        (v.v.x * (v.p.y - self.y) - v.v.y * (v.p.x - self.x)) >= 0.0
    }

    pub fn is_left_from(&self, v: &Vector2D) -> bool {
        (v.v.x * (v.p.y - self.y) - v.v.y * (v.p.x - self.x)) <= 0.0
    }

    pub fn to_point3d(&self) -> Point3D {
        Point3D::new(self.x, self.y, 0.0)
    }

    /// The line from point A (anchor) to this point is leaned on the line defined by the vector V.
    pub fn lean_on(&mut self, vv: Vector2D, a: Point2D) {
        let w = vv.p - a;
        let v = vv.v;

        let r = Point2D::new(self.x - a.x, self.y - a.y); // the vector of the "old" line

        // c is the squared distance between this point and A.
        let c = r.x * r.x + r.y * r.y;

        let mut denominator = v.x * v.x + v.y * v.y;
        // C++: `if (denominator == 0.0) { denominator = 0.0; }` (sic; elsewhere it is 0.0001).
        if denominator == 0.0 {
            denominator = 0.0;
        }

        let p = 2.0 * (v.x * w.x + v.y * w.y) / denominator;
        let q = (w.x * w.x + w.y * w.y - c) / denominator;

        let radicant = 0.25 * p * p - q;

        if radicant >= 0.0 {
            let root = radicant.sqrt();
            let s0 = vv.p + v * (-0.5 * p + root);
            let s1 = vv.p + v * (-0.5 * p - root);

            // Which of the two resulting points S[0] and S[1] is chosen?
            let d0 = s0 - a;
            let d1 = s1 - a;

            if d0.x * r.x + d0.y * r.y > d1.x * r.x + d1.y * r.y {
                self.x = s0.x;
                self.y = s0.y;
            } else {
                self.x = s1.x;
                self.y = s1.y;
            }
        }
    }

    pub fn normalize(&mut self) -> Point2D {
        let l = (self.x * self.x + self.y * self.y).sqrt();
        if l != 0.0 {
            self.x /= l;
            self.y /= l;
        }
        Point2D::new(self.x, self.y)
    }

    /// Turns the vector (x,y) to the right by 90 deg.
    pub fn turn_right(&mut self) -> Point2D {
        let temp = self.x;
        self.x = self.y;
        self.y = -temp;
        Point2D::new(self.x, self.y)
    }

    /// Turns the vector (x,y) to the left by 90 deg.
    pub fn turn_left(&mut self) -> Point2D {
        let temp = self.x;
        self.x = -self.y;
        self.y = temp;
        Point2D::new(self.x, self.y)
    }

    /// Turns the vector by the given angle (in rad) in the math. positive sense.
    pub fn turn(&mut self, angle: f64) {
        let s = angle.sin();
        let c = angle.cos();
        let nx = self.x * c - self.y * s;
        let ny = self.y * c + self.x * s;
        self.x = nx;
        self.y = ny;
    }

    /// The distance of this point from the vector V: negative left of V, otherwise right.
    pub fn get_distance_from(&self, vv: Vector2D) -> f64 {
        let w = Point2D::new(vv.p.x - self.x, vv.p.y - self.y);
        let v = vv.v;
        let mut denominator = v.x * v.x + v.y * v.y;

        if denominator == 0.0 {
            denominator = 0.0001;
        }

        (v.x * w.y - v.y * w.x) / denominator
    }

    pub fn magnitude(&self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    pub fn square_magnitude(&self) -> f64 {
        self.x * self.x + self.y * self.y
    }
}

impl AddAssign for Point2D {
    fn add_assign(&mut self, q: Point2D) {
        self.x += q.x;
        self.y += q.y;
    }
}

impl SubAssign for Point2D {
    fn sub_assign(&mut self, q: Point2D) {
        self.x -= q.x;
        self.y -= q.y;
    }
}

impl MulAssign<f64> for Point2D {
    fn mul_assign(&mut self, d: f64) {
        self.x *= d;
        self.y *= d;
    }
}

impl DivAssign<f64> for Point2D {
    fn div_assign(&mut self, d: f64) {
        self.x /= d;
        self.y /= d;
    }
}

impl Add for Point2D {
    type Output = Point2D;
    fn add(self, q: Point2D) -> Point2D {
        Point2D::new(self.x + q.x, self.y + q.y)
    }
}

impl Sub for Point2D {
    type Output = Point2D;
    fn sub(self, q: Point2D) -> Point2D {
        Point2D::new(self.x - q.x, self.y - q.y)
    }
}

impl Mul<f64> for Point2D {
    type Output = Point2D;
    fn mul(self, d: f64) -> Point2D {
        Point2D::new(self.x * d, self.y * d)
    }
}

impl Mul<Point2D> for f64 {
    type Output = Point2D;
    fn mul(self, p: Point2D) -> Point2D {
        Point2D::new(p.x * self, p.y * self)
    }
}

impl Div<f64> for Point2D {
    type Output = Point2D;
    fn div(self, d: f64) -> Point2D {
        Point2D::new(self.x / d, self.y / d)
    }
}

impl Neg for Point2D {
    type Output = Point2D;
    fn neg(self) -> Point2D {
        Point2D::new(-self.x, -self.y)
    }
}

/// scalarProduct(const Point2D&, const Point2D&).
pub fn scalar_product_2d(p: &Point2D, q: &Point2D) -> f64 {
    p.x * q.x + p.y * q.y
}

// ----------------------------------------------------------------------------
// A 3D point.
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3D {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Point3D { x, y, z }
    }

    pub fn set(&mut self, x: f64, y: f64, z: f64) {
        self.x = x;
        self.y = y;
        self.z = z;
    }

    pub fn is_right_from(&self, v: &Vector2D) -> bool {
        (v.v.x * (v.p.y - self.y) - v.v.y * (v.p.x - self.x)) >= 0.0
    }

    pub fn to_point2d(&self) -> Point2D {
        Point2D::new(self.x, self.y)
    }

    pub fn normalize(&mut self) -> Point3D {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if l != 0.0 {
            self.x /= l;
            self.y /= l;
            self.z /= l;
        }
        Point3D::new(self.x, self.y, self.z)
    }

    pub fn magnitude(&self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }
}

impl AddAssign for Point3D {
    fn add_assign(&mut self, q: Point3D) {
        self.x += q.x;
        self.y += q.y;
        self.z += q.z;
    }
}

impl SubAssign for Point3D {
    fn sub_assign(&mut self, q: Point3D) {
        self.x -= q.x;
        self.y -= q.y;
        self.z -= q.z;
    }
}

impl MulAssign<f64> for Point3D {
    fn mul_assign(&mut self, d: f64) {
        self.x *= d;
        self.y *= d;
        self.z *= d;
    }
}

impl DivAssign<f64> for Point3D {
    fn div_assign(&mut self, d: f64) {
        self.x /= d;
        self.y /= d;
        self.z /= d;
    }
}

impl Add for Point3D {
    type Output = Point3D;
    fn add(self, q: Point3D) -> Point3D {
        Point3D::new(self.x + q.x, self.y + q.y, self.z + q.z)
    }
}

impl Sub for Point3D {
    type Output = Point3D;
    fn sub(self, q: Point3D) -> Point3D {
        Point3D::new(self.x - q.x, self.y - q.y, self.z - q.z)
    }
}

impl Mul<f64> for Point3D {
    type Output = Point3D;
    fn mul(self, d: f64) -> Point3D {
        Point3D::new(self.x * d, self.y * d, self.z * d)
    }
}

impl Mul<Point3D> for f64 {
    type Output = Point3D;
    fn mul(self, p: Point3D) -> Point3D {
        Point3D::new(p.x * self, p.y * self, p.z * self)
    }
}

impl Div<f64> for Point3D {
    type Output = Point3D;
    fn div(self, d: f64) -> Point3D {
        Point3D::new(self.x / d, self.y / d, self.z / d)
    }
}

impl Neg for Point3D {
    type Output = Point3D;
    fn neg(self) -> Point3D {
        Point3D::new(-self.x, -self.y, -self.z)
    }
}

/// scalarProduct(const Point3D&, const Point3D&).
pub fn scalar_product_3d(p: &Point3D, q: &Point3D) -> f64 {
    p.x * q.x + p.y * q.y + p.z * q.z
}

pub fn cross_product(p: &Point3D, q: &Point3D) -> Point3D {
    Point3D::new(p.y * q.z - p.z * q.y, p.z * q.x - p.x * q.z, p.x * q.y - p.y * q.x)
}

// ----------------------------------------------------------------------------
// A 2D vector with a basis point P and a vector v (a line through P).
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vector2D {
    pub p: Point2D,
    pub v: Point2D,
}

impl Vector2D {
    pub fn new(p: Point2D, v: Point2D) -> Self {
        Vector2D { p, v }
    }

    pub fn set(&mut self, p: Point2D, v: Point2D) {
        self.p = p;
        self.v = v;
    }

    /// The point of intersection with V, and its parameter t on this vector.
    pub fn get_intersection_vector(&self, vv: Vector2D) -> (Point2D, f64) {
        let b = vv.p;
        let w = vv.v;
        let v = self.v;
        let p = self.p;

        let mut denominator = v.x * w.y - v.y * w.x;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        let t = (w.x * (p.y - b.y) - w.y * (p.x - b.x)) / denominator;
        (self.get_point(t), t)
    }

    /// The point of intersection with the line L, its parameter t, and whether it is on L.
    pub fn get_intersection_line2d(&self, l: Line2D) -> (Point2D, f64, bool) {
        let b = l.p[0];
        let w = l.p[1] - l.p[0];
        let v = self.v;
        let p = self.p;

        let mut denominator = v.x * w.y - v.y * w.x;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        // Is the point of intersection really ON the line?
        let m = (v.x * (p.y - b.y) - v.y * (p.x - b.x)) / denominator;
        if (m < -0.01) || (m > 1.01) || (l.p[0] == l.p[1]) {
            return (p, 0.0, false);
        }

        let t = (w.x * (p.y - b.y) - w.y * (p.x - b.x)) / denominator;
        (self.get_point(t), t, true)
    }

    /// The point of intersection of the 3D line L with the plane spanned by this vector and
    /// (0, 0, -1).
    pub fn get_intersection_line3d(&self, l: Line3D) -> (Point3D, f64, bool) {
        let b = l.p[0];
        let w = l.p[1] - l.p[0];
        let v = self.v;
        let p = self.p;

        let mut denominator = v.x * w.y - v.y * w.x;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        // Is the intersection ON the line?
        let m = (v.x * (p.y - b.y) - v.y * (p.x - b.x)) / denominator;
        if (m < -0.01) || (m > 1.01) || ((w.x == 0.0) && (w.y == 0.0)) {
            return (Point3D::new(p.x, p.y, 0.0), 0.0, false);
        }

        let t = (w.x * (p.y - b.y) - w.y * (p.x - b.x)) / denominator;
        (l.get_point(m), t, true)
    }

    pub fn normalize(&mut self) {
        let mut argument = self.v.x * self.v.x + self.v.y * self.v.y;
        if (argument != 1.0) && (argument != 0.0) {
            argument = argument.sqrt();
            self.v.x /= argument;
            self.v.y /= argument;
        }
    }

    /// The point P + t*v.
    pub fn get_point(&self, t: f64) -> Point2D {
        self.p + self.v * t
    }

    /// The length of the vector part scaled by t.
    pub fn get_length(&self, t: f64) -> f64 {
        (self.v.x * self.v.x + self.v.y * self.v.y).sqrt() * t
    }

    /// True if the vector part is NOT the null vector.
    pub fn is_not_null(&self) -> bool {
        (self.v.x != 0.0) || (self.v.y != 0.0)
    }
}

// ----------------------------------------------------------------------------
// A 2D line defined by two points.
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Line2D {
    pub p: [Point2D; 2],
}

impl Line2D {
    pub fn new(p0: Point2D, p1: Point2D) -> Self {
        Line2D { p: [p0, p1] }
    }

    pub fn set(&mut self, p0: Point2D, p1: Point2D) {
        self.p[0] = p0;
        self.p[1] = p1;
    }

    /// The intersection of this line with the vector V, its parameter t on this line, and
    /// whether it lies on the line.
    pub fn get_intersection_vector(&self, vv: Vector2D) -> (Point2D, f64, bool) {
        let a = self.p[0];
        let v = self.p[1] - self.p[0];
        let b = vv.p;
        let w = vv.v;

        let orig_den = v.x * w.y - v.y * w.x;
        let mut denominator = orig_den;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        let t = (w.x * (a.y - b.y) - w.y * (a.x - b.x)) / denominator;
        let ok = (t > -0.01) && (t < 1.01) && (orig_den != 0.0);

        (self.get_point(t), t, ok)
    }

    /// The intersection of this line with the line L.
    pub fn get_intersection_line2d(&self, l: Line2D) -> (Point2D, f64, bool) {
        let a = self.p[0];
        let v = self.p[1] - self.p[0];
        let b = l.p[0];
        let w = l.p[1] - l.p[0];

        let orig_den = v.x * w.y - v.y * w.x;
        let mut denominator = orig_den;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        let t = (w.x * (a.y - b.y) - w.y * (a.x - b.x)) / denominator;
        let m = (v.x * (a.y - b.y) - v.y * (a.x - b.x)) / denominator;

        let ok = (t > -0.01) && (t < 1.01) && (m > -0.01) && (m < 1.01) && (orig_den != 0.0);

        (self.get_point(t), t, ok)
    }

    /// The point at the position t in [0..1] on the line.
    pub fn get_point(&self, t: f64) -> Point2D {
        self.p[0] + (self.p[1] - self.p[0]) * t
    }

    pub fn get_length(&self) -> f64 {
        let p = &self.p;
        ((p[1].x - p[0].x) * (p[1].x - p[0].x) + (p[1].y - p[0].y) * (p[1].y - p[0].y)).sqrt()
    }

    /// Is point Q within the bounding box of this line?
    pub fn encloses(&self, q: Point2D) -> bool {
        let (left, right) = if self.p[0].x < self.p[1].x {
            (self.p[0].x, self.p[1].x)
        } else {
            (self.p[1].x, self.p[0].x)
        };

        let (bottom, top) = if self.p[0].y < self.p[1].y {
            (self.p[0].y, self.p[1].y)
        } else {
            (self.p[1].y, self.p[0].y)
        };

        (left - 0.01 < q.x) && (right + 0.01 > q.x) && (bottom - 0.01 < q.y) && (top + 0.01 > q.y)
    }
}

// ----------------------------------------------------------------------------
// A 3D line defined by two points.
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Line3D {
    pub p: [Point3D; 2],
}

impl Line3D {
    pub fn new(p0: Point3D, p1: Point3D) -> Self {
        Line3D { p: [p0, p1] }
    }

    pub fn set(&mut self, p0: Point3D, p1: Point3D) {
        self.p[0] = p0;
        self.p[1] = p1;
    }

    /// The intersection of this line with the plane defined by the vector V (x and y) that
    /// points in z-direction. It is reduced to a 2D intersection.
    pub fn get_intersection_vector(&self, vv: Vector2D) -> (Point3D, f64, bool) {
        let l = Line2D::new(
            Point2D::new(self.p[0].x, self.p[0].y),
            Point2D::new(self.p[1].x, self.p[1].y),
        );
        let (_q, t, ok) = l.get_intersection_vector(vv);

        (self.get_point(t), t, ok)
    }

    pub fn get_point(&self, t: f64) -> Point3D {
        self.p[0] + (self.p[1] - self.p[0]) * t
    }

    pub fn get_length(&self) -> f64 {
        let d = self.p[1] - self.p[0];
        (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
    }
}

// ----------------------------------------------------------------------------
// A circle.
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    pub m: Point2D,
    pub r: f64,
    pub arc_angle: [f64; 2],
}

impl Default for Circle {
    fn default() -> Self {
        Circle { m: Point2D::new(0.0, 0.0), r: 1.0, arc_angle: [0.0, 0.0] }
    }
}

/// Whether the angles are in the valid arc (equal arc angles mean the whole circle).
fn in_arc(arc_angle: &[f64; 2], angle: &[f64; 2]) -> [bool; 2] {
    if arc_angle[0] == arc_angle[1] {
        [true, true]
    } else if arc_angle[1] > arc_angle[0] {
        [
            (angle[0] >= arc_angle[0]) && (angle[0] <= arc_angle[1]),
            (angle[1] >= arc_angle[0]) && (angle[1] <= arc_angle[1]),
        ]
    } else {
        [
            (angle[0] <= arc_angle[1]) || (angle[0] >= arc_angle[0]),
            (angle[1] <= arc_angle[1]) || (angle[1] >= arc_angle[0]),
        ]
    }
}

impl Circle {
    pub fn new(c: Point2D, radius: f64) -> Self {
        Circle { m: Point2D::new(c.x, c.y), r: radius, arc_angle: [0.0, 0.0] }
    }

    pub fn set_valid_arc(&mut self, mut angle0: f64, mut angle1: f64) {
        // arcAngle[0] and [1] are kept in the range 0..2*Pi.
        while angle0 < 0.0 {
            angle0 += 2.0 * M_PI;
        }
        while angle0 > 2.0 * M_PI {
            angle0 -= 2.0 * M_PI;
        }
        self.arc_angle[0] = angle0;

        while angle1 < 0.0 {
            angle1 += 2.0 * M_PI;
        }
        while angle1 > 2.0 * M_PI {
            angle1 -= 2.0 * M_PI;
        }
        self.arc_angle[1] = angle1;
    }

    /// The length of the valid arc (getLength()).
    pub fn get_length(&self) -> f64 {
        self.get_length_between(self.arc_angle[0], self.arc_angle[1])
    }

    /// The arc length from angle a0 to angle a1 in the math. pos. sense (getLength(a0, a1)).
    pub fn get_length_between(&self, mut a0: f64, mut a1: f64) -> f64 {
        while a0 < 0.0 {
            a0 += 2.0 * M_PI;
        }
        while a0 > 2.0 * M_PI {
            a0 -= 2.0 * M_PI;
        }

        while a1 < 0.0 {
            a1 += 2.0 * M_PI;
        }
        while a1 > 2.0 * M_PI {
            a1 -= 2.0 * M_PI;
        }

        if a0 == a1 {
            2.0 * M_PI * self.r
        } else if a1 > a0 {
            self.r * (a1 - a0)
        } else {
            (a1 + (2.0 * M_PI - a0)) * self.r
        }
    }

    pub fn get_point(&self, angle: f64) -> Point2D {
        Point2D::new(self.m.x + self.r * angle.cos(), self.m.y + self.r * angle.sin())
    }

    /// The normal on the circle at the given angle.
    pub fn get_normal(&self, angle: f64) -> Vector2D {
        let c = angle.cos();
        let s = angle.sin();
        let p = Point2D::new(self.m.x + self.r * c, self.m.y + self.r * s);
        let v = Point2D::new(c, s);
        Vector2D::new(p, v)
    }

    /// The point and angle where the vector V intersects the valid arc, and whether it does.
    pub fn get_intersection_vector(&self, vv: Vector2D) -> (Point2D, f64, bool) {
        let mut intersection_angle = 0.0;
        let mut intersection_point = Point2D::new(0.0, 0.0);
        let p = vv.p;
        let v = vv.v;
        let m = self.m;
        let r = self.r;
        let ok;

        let mut denominator = v.x * v.x + v.y * v.y;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        let pp = (2.0 * v.x * (p.x - m.x) + 2.0 * v.y * (p.y - m.y)) / denominator;
        let q = ((p.x - m.x) * (p.x - m.x) + (p.y - m.y) * (p.y - m.y) - r * r) / denominator;

        let radicant = 0.25 * pp * pp - q;

        if radicant < 0.0 {
            // The line does not intersect the circle.
            ok = false;
        } else {
            let root = radicant.sqrt();
            let n = [-0.5 * pp + root, -0.5 * pp - root];

            // The 2 intersection points.
            let s = [p + v * n[0], p + v * n[1]];

            // The angles of the 2 intersection points in [0 .. 2*Pi].
            let mut angle = [0.0; 2];
            angle[0] = (s[0].y - m.y).atan2(s[0].x - m.x);
            if angle[0] < 0.0 {
                angle[0] += 2.0 * M_PI;
            }
            angle[1] = (s[1].y - m.y).atan2(s[1].x - m.x);
            if angle[1] < 0.0 {
                angle[1] += 2.0 * M_PI;
            }

            let is_in_arc = in_arc(&self.arc_angle, &angle);

            if is_in_arc[0] && is_in_arc[1] {
                // Both intersections are in the valid arc: select the point closest to P.
                ok = true;
                if (s[0].x - p.x) * (s[0].x - p.x) + (s[0].y - p.y) * (s[0].y - p.y)
                    < (s[1].x - p.x) * (s[1].x - p.x) + (s[1].y - p.y) * (s[1].y - p.y)
                {
                    intersection_angle = angle[0];
                    intersection_point = s[0];
                } else {
                    intersection_angle = angle[1];
                    intersection_point = s[1];
                }
            } else if is_in_arc[0] {
                ok = true;
                intersection_angle = angle[0];
                intersection_point = s[0];
            } else if is_in_arc[1] {
                ok = true;
                intersection_angle = angle[1];
                intersection_point = s[1];
            } else {
                ok = false;
            }
        }

        (intersection_point, intersection_angle, ok)
    }

    /// The point and angle where the line L intersects the valid arc, and whether it does.
    pub fn get_intersection_line2d(&self, l: Line2D) -> (Point2D, f64, bool) {
        let mut intersection_angle = 0.0;
        let mut intersection_point = Point2D::new(0.0, 0.0);
        let p = l.p[0];
        let v = l.p[1] - l.p[0];
        let m = self.m;
        let r = self.r;
        let ok;

        let mut denominator = v.x * v.x + v.y * v.y;
        if denominator == 0.0 {
            denominator = 0.0001;
        }

        let pp = (2.0 * v.x * (p.x - m.x) + 2.0 * v.y * (p.y - m.y)) / denominator;
        let q = ((p.x - m.x) * (p.x - m.x) + (p.y - m.y) * (p.y - m.y) - r * r) / denominator;

        let radicant = 0.25 * pp * pp - q;

        if radicant < 0.0 {
            ok = false;
        } else {
            let root = radicant.sqrt();
            let n = [-0.5 * pp + root, -0.5 * pp - root];

            let s = [p + v * n[0], p + v * n[1]];

            let mut angle = [0.0; 2];
            angle[0] = (s[0].y - m.y).atan2(s[0].x - m.x);
            if angle[0] < 0.0 {
                angle[0] += 2.0 * M_PI;
            }
            angle[1] = (s[1].y - m.y).atan2(s[1].x - m.x);
            if angle[1] < 0.0 {
                angle[1] += 2.0 * M_PI;
            }

            // Are the intersections on the line?
            let is_in_line = [(n[0] >= -0.01) && (n[0] <= 1.01), (n[1] >= -0.01) && (n[1] <= 1.01)];

            let is_in_arc = in_arc(&self.arc_angle, &angle);

            let is_ok = [is_in_line[0] && is_in_arc[0], is_in_line[1] && is_in_arc[1]];

            if is_ok[0] && is_ok[1] {
                ok = true;
                if (s[0].x - p.x) * (s[0].x - p.x) + (s[0].y - p.y) * (s[0].y - p.y)
                    < (s[1].x - p.x) * (s[1].x - p.x) + (s[1].y - p.y) * (s[1].y - p.y)
                {
                    intersection_angle = angle[0];
                    intersection_point = s[0];
                } else {
                    intersection_angle = angle[1];
                    intersection_point = s[1];
                }
            } else if is_ok[0] {
                ok = true;
                intersection_angle = angle[0];
                intersection_point = s[0];
            } else if is_ok[1] {
                ok = true;
                intersection_angle = angle[1];
                intersection_point = s[1];
            } else {
                ok = false;
            }
        }

        (intersection_point, intersection_angle, ok)
    }

    pub fn get_tangent_contact_angle(&self, h: Point2D, uhrzeiger: bool) -> f64 {
        let p = h.x - self.m.x;
        let q = h.y - self.m.y;
        let r = self.r;
        let radikant = p * p + q * q - r * r;

        if radikant < 0.0 {
            return 0.0;
        }
        let mut n = radikant.sqrt();

        if uhrzeiger {
            n = -n;
        }

        (p * n + q * r).atan2(p * r - q * n)
    }

    pub fn get_bend(&self) -> f64 {
        let mut a = self.r;
        if a <= 0.0 {
            a = 0.0001;
        }
        -1.0 / a
    }

    /// True if P is within the circle (isIncluding(Point2D)).
    pub fn is_including_point(&self, p: Point2D) -> bool {
        let w = p - self.m;
        w.x * w.x + w.y * w.y <= self.r * self.r
    }

    /// True if L is completely within the circle (isIncluding(Line2D)).
    pub fn is_including_line(&self, l: Line2D) -> bool {
        self.is_including_point(l.p[0]) && self.is_including_point(l.p[1])
    }

    /// True if L intersects the ENTIRE circle at least once.
    pub fn has_intersection_with(&self, l: Line2D) -> bool {
        let w = l.p[0] - self.m;
        let mut v = l.p[1] - l.p[0];
        v.normalize();
        let length = l.get_length();

        let p = 2.0 * (w.x * v.x + w.y * v.y);
        let q = w.x * w.x + w.y * w.y - self.r * self.r;
        let mut root = 0.25 * p * p - q;

        if root <= 0.0 {
            return false;
        }

        root = root.sqrt();
        let t = [-0.5 * p + root, -0.5 * p - root];

        if (t[0] >= 0.0) && (t[0] <= length) {
            return true;
        }
        if (t[1] >= 0.0) && (t[1] <= length) {
            return true;
        }

        false
    }

    /// The common tangent of this circle and the circle K, as the line between the two
    /// touching points; the one left of the vector [M -> K.M].
    pub fn get_common_left_tangent_with(&self, k: Circle) -> Line2D {
        let mut l = Line2D::new(Point2D::new(0.0, 0.0), Point2D::new(1.0, 1.0));

        let mut length = (k.m - self.m).magnitude();
        if length == 0.0 {
            length = 0.0001;
        }
        let cos_angle = (self.r - k.r) / length;

        if (cos_angle > -1.0) && (cos_angle < 1.0) {
            let angle = cos_angle.acos(); // always the pos. angle
            let mut w = k.m - self.m;
            w.turn(angle);
            w.normalize();

            l.p[0] = self.m + w * self.r;
            l.p[1] = k.m + w * k.r;
        }

        l
    }
}

/// The angle of the point on the circle (C, r) where a tangent through point H touches it.
pub fn get_circle_tangent(h: Point2D, c: Point2D, r: f64, uhrzeiger: bool) -> f64 {
    let p = h.x - c.x;
    let q = h.y - c.y;
    let radikant = p * p + q * q - r * r;

    if radikant < 0.0 {
        return 0.0;
    }
    let mut n = radikant.sqrt();

    if uhrzeiger {
        n = -n;
    }

    (p * n + q * r).atan2(p * r - q * n)
}

// ----------------------------------------------------------------------------
// An ellipse.
// ----------------------------------------------------------------------------

pub const NUM_ELLIPSE_PROPS: usize = 33;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ellipse2D {
    pub half_width: f64,
    pub half_height: f64,
    pub m: Point2D,

    prop_angle: [f64; NUM_ELLIPSE_PROPS],
    prop_position: [f64; NUM_ELLIPSE_PROPS],
    perimeter: f64,
}

impl Default for Ellipse2D {
    fn default() -> Self {
        Ellipse2D::new(Point2D::new(0.0, 0.0), 1.0, 1.0)
    }
}

impl Ellipse2D {
    pub fn new(m: Point2D, half_width: f64, half_height: f64) -> Self {
        let mut e = Ellipse2D {
            half_width: 0.0,
            half_height: 0.0,
            m: Point2D::default(),
            prop_angle: [0.0; NUM_ELLIPSE_PROPS],
            prop_position: [0.0; NUM_ELLIPSE_PROPS],
            perimeter: 0.0,
        };
        e.set(m, half_width, half_height);
        e
    }

    pub fn set(&mut self, m: Point2D, half_width: f64, half_height: f64) {
        self.m = m;
        self.half_width = half_width;
        self.half_height = half_height;

        let mut prop_p = [Point2D::default(); NUM_ELLIPSE_PROPS];

        // The point on the ellipse for each support angle.
        for i in 0..NUM_ELLIPSE_PROPS {
            self.prop_angle[i] = 2.0 * M_PI * (i as f64) / ((NUM_ELLIPSE_PROPS - 1) as f64);
            prop_p[i] = self.get_point(self.prop_angle[i]);
        }

        // The distance of each support point from the start.
        self.prop_position[0] = 0.0;

        for i in 1..NUM_ELLIPSE_PROPS {
            self.prop_position[i] = self.prop_position[i - 1] + (prop_p[i] - prop_p[i - 1]).magnitude();
        }

        self.perimeter = self.prop_position[NUM_ELLIPSE_PROPS - 1];
    }

    // C++: the midpoint M is not added (the point is relative to the centre).
    pub fn get_point(&self, angle: f64) -> Point2D {
        Point2D::new(angle.cos() * self.half_width, angle.sin() * self.half_height)
    }

    /// The angle at the position t in [0..1], where t is the arc length from the point at angle
    /// 0, normalized to the perimeter.
    pub fn get_angle(&self, t: f64) -> f64 {
        let mut u = t * self.perimeter;
        if u < 0.0 {
            u = 0.0;
        }
        if u > self.perimeter {
            u = self.perimeter;
        }

        let mut i = 0;
        while (i < NUM_ELLIPSE_PROPS - 2) && (u > self.prop_position[i + 1]) {
            i += 1;
        }

        let mut a = self.prop_position[i + 1] - self.prop_position[i];
        if a == 0.0 {
            a = 0.0001;
        }

        self.prop_angle[i] + ((self.prop_angle[i + 1] - self.prop_angle[i]) * (u - self.prop_position[i])) / a
    }

    pub fn get_perimeter(&self) -> f64 {
        self.perimeter
    }
}

/// The angle of a point P on the ellipse with midpoint C and half-axes a (horizontal) and b
/// (vertical) for which HP is a tangent to the ellipse.
pub fn get_ellipse_tangent(h: Point2D, c: Point2D, a: f64, b: f64, uhrzeiger: bool) -> f64 {
    let r = c - h;

    let mut radikant = r.x * r.x * b * b - b * b * a * a + r.y * r.y * a * a;
    if radikant < 0.0 {
        radikant = 0.0;
    }
    let root = radikant.sqrt();

    let mut deno = r.x * r.x * b * b + r.y * r.y * a * a;
    const EPSILON: f64 = 0.000001;
    if deno.abs() < EPSILON {
        deno = EPSILON;
    }

    let alpha0 = (-b * (r.y * a * a + r.x * root) / deno).atan2(-a * (r.x * b * b - r.y * root) / deno);

    let alpha1 = (-b * (r.y * a * a - r.x * root) / deno).atan2(-a * (r.x * b * b + r.y * root) / deno);

    // Vector from H to the point on the ellipse at angle alpha0.
    let cos = alpha0.cos();
    let sin = alpha0.sin();
    let v1 = c + Point2D::new(a * cos, b * sin) - h;

    // Tangent to the ellipse at angle alpha0.
    let v2 = Point2D::new(-a * sin, b * cos);

    let test = v1.x * v2.x + v1.y * v2.y;

    if ((test >= 0.0) && uhrzeiger) || ((test < 0.0) && !uhrzeiger) {
        alpha1
    } else {
        alpha0
    }
}
