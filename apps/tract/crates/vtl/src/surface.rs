// Port of Surface.cpp/.h from VocalTractLab (Peter Birkholz, GPL-3).
//
// A surface of the vocal tract model: a 2D array of vertices with two triangles between each
// four neighbouring vertices. Differences in form:
// - The C++ heap arrays (vertex, triangle, edge, sequence) are Vecs.
// - A tile holds its triangle indices in a Vec that grows up to MAX_TILE_TRIANGLES, instead of a
//   fixed array of 666 ints (15 x 15 tiles of those make 600 kB per surface in the C++); what
//   fits and what does not is the same.
// - Members the C++ leaves uninitialized (Vertex::wasTested, Edge::wasTested, the triangle
//   normals and areas before calculateNormals(), the tile borders before
//   prepareIntersections()) start as 0/false. They are always written before they are read
//   by VocalTract.
// - wasTested of the vertices and edges is the number of the intersecting plane they were last
//   tested for (`tested_plane`), not a flag that prepareIntersection() clears for every vertex
//   and edge of the surface (that clearing was a sixth of calculateAll()): the same vertices and
//   edges are tested for each plane, with the same results. A vertex's side of the line
//   (the C++ keeps it in Vertex::reserved) is in `vertex_side`, a short list beside the
//   vertices; `Vertex::reserved` is not used.
// - The intersections read the coordinates of the vertices and the corners and edges of the
//   triangles from short lists of their own (`position`, `triangle_corners`, `triangle_edges`)
//   that say the same as `vertex[..].coord` and `triangle[..].vertex/.edge`: a Vertex is 96
//   bytes and a Triangle 136, and a cut looks at a few numbers of many of them. The
//   coordinates are set with set_vertex() and set_vertex_xyz() only, which write both.
// - getTriangleIntersection() first looks at the sides of the three corners: when all are left
//   or all are right of the line, no edge is cut, and the edges are not looked at (the C++
//   tests each of them and finds that; an edge tested later gives the same).
// - cut_triangle_once() (Plint's own) is getTriangleIntersection() for a list in which a
//   triangle comes several times (get_triangle_list() gives every tile's): it says so for the
//   repeats instead of making the same cut again.
// - getTriangleIntersection() returns the cut (P0, P1, n) as an Option instead of filling
//   out-parameters; the C++ leaves them untouched when it returns false.
// - saveAsObjFile() is the mesh export and is not ported (PORTING.md).

use crate::geometry::{cross_product, scalar_product_3d, Point2D, Point3D};
use crate::signal::double_to_int;
use std::io::{Read, Write};

/// A vertex of the surface.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    pub coord: Point3D,
    pub rib: i32,
    pub rib_point: i32,
    pub num_associates: i32,
    pub associated_triangle: [i32; Surface::NUM_ASSOCIATED_TRIANGLES],
    pub associated_corner: [i32; Surface::NUM_ASSOCIATED_TRIANGLES],
    /// Vertex position in relation to a line: -1 = left, +1 = right, 0 = on the line.
    pub reserved: i32,
}

/// The side of a vertex in relation to the intersection line: -1 = left, +1 = right, 0 = on the
/// line (C++: Vertex::reserved), and the line (Surface::plane) it was tested for (C++:
/// Vertex::wasTested).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VertexSide {
    tested_plane: u32,
    side: i32,
}

/// A triangle defined by three vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Triangle {
    /// Indices of the 3 vertices.
    pub vertex: [i32; 3],
    /// Indices of the 3 edges.
    pub edge: [i32; 3],
    /// Plane normals at the vertex positions.
    pub corner_normal: [Point3D; 3],
    /// Normal of the triangle.
    pub plane_normal: Point3D,
    pub area: f64,
    /// The z-value used for the painter's algorithm.
    pub distance: f64,
}

/// An edge defined by two vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Edge {
    pub vertex: [i32; 2],
    /// Was the edge intersected by the intersecting plane?
    pub is_intersected: bool,
    /// The intersecting plane (Surface::plane) the edge was tested for (C++: wasTested).
    pub tested_plane: u32,
    /// Projection of the intersection point on the intersecting plane.
    pub intersection: Point2D,
}

/// A rectangular part of the bounding box of the surface in the xy-plane, with the indices of
/// all triangles that overlap it (for faster intersections).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tile {
    pub triangle: Vec<i32>,
}

impl Tile {
    pub fn num_triangles(&self) -> i32 {
        self.triangle.len() as i32
    }
}

#[derive(Clone, Debug)]
pub struct Surface {
    /// Number of vertices in the first dimension.
    pub num_ribs: i32,
    /// Number of vertices in the second dimension.
    pub num_rib_points: i32,
    pub num_triangles: i32,
    pub num_vertices: i32,
    pub num_edges: i32,

    pub vertex: Vec<Vertex>,
    pub triangle: Vec<Triangle>,
    pub edge: Vec<Edge>,
    /// The order in which the triangles must be painted with the painter's algorithm.
    pub sequence: Vec<i32>,

    /// The tiles, tile[x][y] at index x*MAX_TILES_Y + y.
    pub tile: Vec<Tile>,
    pub left_border: f64,
    pub right_border: f64,
    pub top_border: f64,
    pub bottom_border: f64,

    pub tile_width: f64,
    pub tile_height: f64,
    pub num_tiles_x: i32,
    pub num_tiles_y: i32,

    /// The angle that separates between smooth shading and an edge.
    pub crease_angle_deg: f64,

    /// Origin of the intersecting plane/line (in the xy-plane).
    line_point: Point2D,
    /// The line origin moved to the left (with respect to the line) by a tiny amount.
    left_line_point: Point2D,
    /// The line origin moved to the right by a tiny amount.
    right_line_point: Point2D,
    /// Normalized direction of the intersecting line.
    line_vector: Point2D,
    /// The number of the intersecting plane: prepare_intersection() counts them (never 0).
    plane: u32,
    /// For cut_triangle_once(): the plane each triangle was last cut for, and what the caller
    /// noted about that cut.
    triangle_plane: Vec<u32>,
    triangle_note: Vec<bool>,
    vertex_side: Vec<VertexSide>,
    /// vertex[..].coord, triangle[..].vertex and triangle[..].edge again, close together.
    position: Vec<Point3D>,
    triangle_corners: Vec<[i32; 3]>,
    triangle_edges: Vec<[i32; 3]>,
}

/// What cut_triangle_once() found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TriangleCut {
    /// The triangle is not cut by the plane (asked for the first time).
    None,
    /// The cut (P0, P1, n) of get_triangle_intersection(), for the first time with this plane.
    First(Point2D, Point2D, Point2D),
    /// The triangle was asked for with this plane before: the note of the caller about its cut
    /// (false if it is not cut).
    Repeat(bool),
}

impl Default for Surface {
    fn default() -> Self {
        Surface::new()
    }
}

impl Surface {
    /// Maximal number of triangles sharing the same vertex.
    pub const NUM_ASSOCIATED_TRIANGLES: usize = 6;
    /// Max. number of tiles in horizontal direction.
    pub const MAX_TILES_X: i32 = 15;
    /// Max. number of tiles in vertical direction.
    pub const MAX_TILES_Y: i32 = 15;
    /// The most tiles a line passes: two for each column (or row) of tiles.
    pub const MAX_LINE_TILES: usize = 2 * Surface::MAX_TILES_X as usize;
    /// Max. number of triangles per tile.
    pub const MAX_TILE_TRIANGLES: i32 = 150000 / (Surface::MAX_TILES_X * Surface::MAX_TILES_Y);

    pub const STANDARD_TILE_WIDTH: f64 = 0.5;
    pub const STANDARD_TILE_HEIGHT: f64 = 0.5;
    /// The default angle that separates between smooth shading and an edge.
    pub const STANDARD_CREASE_ANGLE_DEGREE: f64 = 70.0;

    /// An empty surface; init() gives it its dimensions.
    pub fn new() -> Self {
        Surface::with_size(0, 0)
    }

    /// A surface with the given number of ribs and vertices per rib.
    pub fn with_size(ribs: i32, rib_points: i32) -> Self {
        let mut s = Surface {
            num_ribs: 0,
            num_rib_points: 0,
            num_triangles: 0,
            num_vertices: 0,
            num_edges: 0,
            vertex: Vec::new(),
            triangle: Vec::new(),
            edge: Vec::new(),
            sequence: Vec::new(),
            tile: vec![Tile::default(); (Surface::MAX_TILES_X * Surface::MAX_TILES_Y) as usize],
            left_border: 0.0,
            right_border: 0.0,
            top_border: 0.0,
            bottom_border: 0.0,
            tile_width: 0.0,
            tile_height: 0.0,
            num_tiles_x: 0,
            num_tiles_y: 0,
            crease_angle_deg: Surface::STANDARD_CREASE_ANGLE_DEGREE,
            line_point: Point2D::default(),
            left_line_point: Point2D::default(),
            right_line_point: Point2D::default(),
            line_vector: Point2D::default(),
            // Not the 0 that new vertices and edges carry: nothing is tested yet.
            plane: 1,
            triangle_plane: Vec::new(),
            triangle_note: Vec::new(),
            vertex_side: Vec::new(),
            position: Vec::new(),
            triangle_corners: Vec::new(),
            triangle_edges: Vec::new(),
        };
        s.init(ribs, rib_points);
        s
    }

    pub fn clear(&mut self) {
        self.vertex.clear();
        self.triangle.clear();
        self.edge.clear();
        self.sequence.clear();
        self.triangle_plane.clear();
        self.triangle_note.clear();
        self.vertex_side.clear();
        self.position.clear();
        self.triangle_corners.clear();
        self.triangle_edges.clear();

        self.num_ribs = 0;
        self.num_rib_points = 0;
        self.num_triangles = 0;
        self.num_vertices = 0;
        self.num_edges = 0;
    }

    /// Initializes the surface with the given dimensions: vertices, edges and triangles.
    pub fn init(&mut self, ribs: i32, rib_points: i32) {
        self.clear();

        self.num_ribs = ribs;
        self.num_rib_points = rib_points;

        if (ribs == 0) || (rib_points == 0) {
            self.num_triangles = 0;
            self.num_vertices = 0;
            self.num_edges = 0;
            return;
        } else {
            self.num_triangles = 2 * (self.num_ribs - 1) * (self.num_rib_points - 1);
            self.num_vertices = self.num_ribs * self.num_rib_points;
            self.num_edges =
                3 * self.num_ribs * self.num_rib_points - 2 * self.num_ribs - 2 * self.num_rib_points + 1;
        }

        let nr = self.num_ribs;
        let np = self.num_rib_points;

        self.vertex = vec![Vertex::default(); self.num_vertices as usize];
        self.triangle = vec![Triangle::default(); self.num_triangles as usize];
        self.edge = vec![Edge::default(); self.num_edges as usize];
        self.sequence = vec![0; self.num_triangles as usize];
        self.triangle_plane = vec![0; self.num_triangles as usize];
        self.triangle_note = vec![false; self.num_triangles as usize];
        self.vertex_side = vec![VertexSide::default(); self.num_vertices as usize];
        self.position = vec![Point3D::default(); self.num_vertices as usize];

        // The rib and rib point of every vertex.
        for i in 0..nr {
            for j in 0..np {
                let adr = (i * np + j) as usize;
                self.vertex[adr].rib = i;
                self.vertex[adr].rib_point = j;
            }
        }

        // The end points of the edges.
        let mut e = 0usize;

        // Horizontal edges.
        for j in 0..np {
            for i in 0..nr - 1 {
                self.edge[e].vertex = [i * np + j, (i + 1) * np + j];
                e += 1;
            }
        }

        // Vertical edges.
        for i in 0..nr {
            for j in 0..np - 1 {
                self.edge[e].vertex = [i * np + j, i * np + j + 1];
                e += 1;
            }
        }

        // Diagonal edges.
        for j in 0..np - 1 {
            for i in 0..nr - 1 {
                self.edge[e].vertex = [i * np + j, (i + 1) * np + j + 1];
                e += 1;
            }
        }

        // The corners and edges of the triangles.
        let mut t = 0usize;
        let a = np * (nr - 1);
        let b = a + (np - 1) * nr;

        for i in 0..nr - 1 {
            for j in 0..np - 1 {
                self.triangle[t].vertex = [i * np + j, (i + 1) * np + j + 1, i * np + j + 1];
                self.triangle[t].edge = [
                    b + j * (nr - 1) + i,       // diagonal edge
                    (j + 1) * (nr - 1) + i,     // horizontal edge
                    a + i * (np - 1) + j,       // vertical edge
                ];
                t += 1;

                self.triangle[t].vertex = [i * np + j, (i + 1) * np + j, (i + 1) * np + j + 1];
                self.triangle[t].edge = [
                    b + j * (nr - 1) + i,       // diagonal edge
                    j * (nr - 1) + i,           // horizontal edge
                    a + (i + 1) * (np - 1) + j, // vertical edge
                ];
                t += 1;
            }
        }

        self.copy_triangle_indices();

        // The triangles at each vertex.
        for v in self.vertex.iter_mut() {
            v.reserved = 0;
            v.num_associates = 0;
            v.associated_triangle = [-1; Surface::NUM_ASSOCIATED_TRIANGLES];
            v.associated_corner = [-1; Surface::NUM_ASSOCIATED_TRIANGLES];
        }
        self.associate_triangles();

        // Distance and order of the triangles.
        for i in 0..self.num_triangles as usize {
            self.triangle[i].distance = 0.0;
            self.sequence[i] = i as i32;
        }

        for e in self.edge.iter_mut() {
            e.is_intersected = false;
            e.intersection.set(0.0, 0.0);
        }
    }

    /// Brings triangle_corners and triangle_edges up to date with the triangles.
    fn copy_triangle_indices(&mut self) {
        self.triangle_corners = self.triangle.iter().map(|t| t.vertex).collect();
        self.triangle_edges = self.triangle.iter().map(|t| t.edge).collect();
    }

    fn associate_triangles(&mut self) {
        for i in 0..self.num_triangles as usize {
            for j in 0..3 {
                let k = self.triangle[i].vertex[j] as usize;
                let v = &mut self.vertex[k];
                v.associated_triangle[v.num_associates as usize] = i as i32;
                v.associated_corner[v.num_associates as usize] = j as i32;
                v.num_associates += 1;
            }
        }
    }

    /// Sets the coordinates of the given vertex.
    #[inline]
    pub fn set_vertex_xyz(&mut self, rib: i32, rib_point: i32, x: f64, y: f64, z: f64) {
        let adr = (rib * self.num_rib_points + rib_point) as usize;
        self.vertex[adr].coord.x = x;
        self.vertex[adr].coord.y = y;
        self.vertex[adr].coord.z = z;
        self.position[adr] = Point3D::new(x, y, z);
    }

    /// Sets the coordinates of the given vertex.
    #[inline]
    pub fn set_vertex(&mut self, rib: i32, rib_point: i32, p: Point3D) {
        let adr = (rib * self.num_rib_points + rib_point) as usize;
        self.vertex[adr].coord = p;
        self.position[adr] = p;
    }

    /// The coordinates of the given vertex.
    #[inline]
    pub fn get_vertex(&self, rib: i32, rib_point: i32) -> Point3D {
        self.position[(rib * self.num_rib_points + rib_point) as usize]
    }

    /// The index of the given vertex.
    #[inline]
    pub fn get_vertex_index(&self, rib: i32, rib_point: i32) -> i32 {
        rib * self.num_rib_points + rib_point
    }

    /// Sets the normal vector of the given vertex in all triangles that share it.
    pub fn set_normal(&mut self, rib: i32, rib_point: i32, normal: Point3D) {
        let adr = (rib * self.num_rib_points + rib_point) as usize;
        let v = self.vertex[adr];
        for i in 0..v.num_associates as usize {
            self.triangle[v.associated_triangle[i] as usize].corner_normal[v.associated_corner[i] as usize] = normal;
        }
    }

    /// The average normal of the given vertex.
    pub fn get_normal(&self, rib: i32, rib_point: i32) -> Point3D {
        let mut normal = Point3D::new(0.0, 0.0, 0.0);
        let adr = (rib * self.num_rib_points + rib_point) as usize;
        let v = &self.vertex[adr];

        for i in 0..v.num_associates as usize {
            normal += self.triangle[v.associated_triangle[i] as usize].corner_normal[v.associated_corner[i] as usize];
        }

        normal.normalize();
        normal
    }

    /// Swaps the orientation of the surface normals by changing the vertex order of the
    /// triangles. The normals should point to the "outside" of the surface for shading.
    pub fn swap_triangle_orientation(&mut self) {
        for t in self.triangle.iter_mut() {
            t.vertex.swap(0, 2);
        }
        self.copy_triangle_indices();

        for v in self.vertex.iter_mut() {
            v.num_associates = 0;
            v.associated_triangle = [-1; Surface::NUM_ASSOCIATED_TRIANGLES];
            v.associated_corner = [-1; Surface::NUM_ASSOCIATED_TRIANGLES];
        }
        self.associate_triangles();
    }

    /// The normalized normal vectors of the triangles and at the vertices.
    pub fn calculate_normals(&mut self) {
        // The normals of all triangles, carried over to the corners.
        for t in self.triangle.iter_mut() {
            let p0 = t.vertex[0] as usize;
            let p1 = t.vertex[1] as usize;
            let p2 = t.vertex[2] as usize;

            let v0 = self.vertex[p1].coord - self.vertex[p0].coord;
            let v1 = self.vertex[p2].coord - self.vertex[p0].coord;

            // The length of the normal is proportional to the area.
            t.plane_normal = cross_product(&v0, &v1);
            let length = t.plane_normal.magnitude();
            t.area = 0.5 * length;

            t.plane_normal.normalize();

            // The corner normals start with the plane normal, scaled with the area.
            for k in 0..3 {
                t.corner_normal[k] = t.area * t.plane_normal;
            }
        }

        // The corner normal of each vertex in each triangle (C++: 3.1415 for pi).
        let cos_crease_angle = (self.crease_angle_deg * 3.1415 / 180.0).cos();

        for i in 0..self.num_vertices as usize {
            let v = self.vertex[i];
            // Check every pair of triangles at this vertex.
            for j in 0..(v.num_associates - 1).max(0) as usize {
                let tj = v.associated_triangle[j] as usize;
                let plane_normal0 = self.triangle[tj].plane_normal;
                let area0 = self.triangle[tj].area;

                for k in j + 1..v.num_associates as usize {
                    let tk = v.associated_triangle[k] as usize;
                    let plane_normal1 = self.triangle[tk].plane_normal;
                    let area1 = self.triangle[tk].area;

                    let cos_angle = scalar_product_3d(&plane_normal0, &plane_normal1);

                    if cos_angle > cos_crease_angle {
                        // Add the plane normals of the triangles j and k to each other's corner.
                        let cj = v.associated_corner[j] as usize;
                        let ck = v.associated_corner[k] as usize;
                        self.triangle[tj].corner_normal[cj] += area1 * plane_normal1;
                        self.triangle[tk].corner_normal[ck] += area0 * plane_normal0;
                    }
                }
            }
        }

        // All corner normals get the length 1.
        for t in self.triangle.iter_mut() {
            for k in 0..3 {
                t.corner_normal[k].normalize();
            }
        }
    }

    /// Flips the normal vectors at all vertices inside out.
    pub fn flip_normals(&mut self) {
        for i in 0..self.num_ribs {
            for j in 0..self.num_rib_points {
                let n = self.get_normal(i, j);
                self.set_normal(i, j, -n);
            }
        }
    }

    /// The order in which the triangles must be painted with the painter's algorithm (smallest
    /// z first), into `sequence`. The centers of the triangles are transformed with `matrix`,
    /// given in transposed form: row 1 is [m0, m4, m8, m12], row 2 [m1, m5, m9, m13], etc.
    pub fn calculate_paint_sequence(&mut self, matrix: &[f64; 16]) {
        for i in 0..self.num_triangles as usize {
            let v0 = self.triangle[i].vertex[0] as usize;
            let v1 = self.triangle[i].vertex[1] as usize;
            let v2 = self.triangle[i].vertex[2] as usize;

            let m = (self.vertex[v0].coord + self.vertex[v1].coord + self.vertex[v2].coord) / 3.0;

            let z = matrix[2] * m.x + matrix[6] * m.y + matrix[10] * m.z + matrix[14];
            let w = matrix[3] * m.x + matrix[7] * m.y + matrix[11] * m.z + matrix[15];

            self.triangle[i].distance = z / w;
            self.sequence[i] = i as i32;
        }

        self.quick_sort(0, self.num_triangles - 1);
    }

    /// Sorts the triangles by their distance (smallest first).
    fn quick_sort(&mut self, first_index: i32, last_index: i32) {
        if (self.num_triangles < 1) || (first_index > last_index) {
            return;
        }

        let mut left = first_index;
        let mut right = last_index;
        let pivot = self.triangle[self.sequence[((first_index + last_index) / 2) as usize] as usize].distance;

        loop {
            while self.triangle[self.sequence[left as usize] as usize].distance < pivot {
                left += 1;
            }
            while self.triangle[self.sequence[right as usize] as usize].distance > pivot {
                right -= 1;
            }
            if left <= right {
                self.sequence.swap(left as usize, right as usize);
                left += 1;
                right -= 1;
            }
            if left > right {
                break;
            }
        }

        if first_index < right {
            self.quick_sort(first_index, right);
        }
        if left < last_index {
            self.quick_sort(left, last_index);
        }
    }

    /// Reverses the paint sequence (for Direct3D, where z points into the screen).
    pub fn reverse_paint_sequence(&mut self) {
        let n = self.num_triangles;
        for i in 0..n / 2 {
            self.sequence.swap(i as usize, (n - 1 - i) as usize);
        }
    }

    // ------------------------------------------------------------------------
    // Intersections.
    // ------------------------------------------------------------------------

    /// Assigns each triangle to all tiles overlapped by its bounding box. Must be called before
    /// get_triangle_list().
    pub fn prepare_intersections(&mut self) {
        const EXTREME: f64 = 1000000.0;
        const EPSILON: f64 = 0.1;

        // The bounding box of the surface.
        self.left_border = EXTREME;
        self.right_border = -EXTREME;
        self.bottom_border = EXTREME;
        self.top_border = -EXTREME;

        for v in self.vertex.iter() {
            let q = &v.coord;
            if q.x < self.left_border {
                self.left_border = q.x;
            }
            if q.x > self.right_border {
                self.right_border = q.x;
            }
            if q.y < self.bottom_border {
                self.bottom_border = q.y;
            }
            if q.y > self.top_border {
                self.top_border = q.y;
            }
        }

        self.left_border -= EPSILON;
        self.bottom_border -= EPSILON;
        self.right_border += EPSILON;
        self.top_border += EPSILON;

        self.num_tiles_x = double_to_int((self.right_border - self.left_border) / Surface::STANDARD_TILE_WIDTH) + 1;
        self.num_tiles_y = double_to_int((self.top_border - self.bottom_border) / Surface::STANDARD_TILE_HEIGHT) + 1;

        if self.num_tiles_x < 1 {
            self.num_tiles_x = 1;
        }
        if self.num_tiles_y < 1 {
            self.num_tiles_y = 1;
        }
        if self.num_tiles_x > Surface::MAX_TILES_X {
            self.num_tiles_x = Surface::MAX_TILES_X;
        }
        if self.num_tiles_y > Surface::MAX_TILES_Y {
            self.num_tiles_y = Surface::MAX_TILES_Y;
        }

        self.tile_width = (self.right_border - self.left_border) / self.num_tiles_x as f64;
        self.tile_height = (self.top_border - self.bottom_border) / self.num_tiles_y as f64;

        // Make all tiles empty.
        for x in 0..self.num_tiles_x {
            for y in 0..self.num_tiles_y {
                self.tile[(x * Surface::MAX_TILES_Y + y) as usize].triangle.clear();
            }
        }

        // Fill the tiles with the triangles.
        for i in 0..self.num_triangles as usize {
            // The bounding box of triangle i.
            let mut min_x = EXTREME;
            let mut min_y = EXTREME;
            let mut max_x = -EXTREME;
            let mut max_y = -EXTREME;

            for x in 0..3 {
                let p = self.vertex[self.triangle[i].vertex[x] as usize].coord;
                if p.x < min_x {
                    min_x = p.x;
                }
                if p.x > max_x {
                    max_x = p.x;
                }
                if p.y < min_y {
                    min_y = p.y;
                }
                if p.y > max_y {
                    max_y = p.y;
                }
            }

            min_x -= EPSILON;
            max_x += EPSILON;
            min_y -= EPSILON;
            max_y += EPSILON;

            // Add the triangle to all tiles overlapping the bounding box.
            let mut left_tile = double_to_int((min_x - self.left_border) / self.tile_width);
            let mut right_tile = double_to_int((max_x - self.left_border) / self.tile_width);
            let mut bottom_tile = double_to_int((min_y - self.bottom_border) / self.tile_height);
            let mut top_tile = double_to_int((max_y - self.bottom_border) / self.tile_height);

            if left_tile < 0 {
                left_tile = 0;
            }
            if right_tile < 0 {
                right_tile = 0;
            }
            if bottom_tile < 0 {
                bottom_tile = 0;
            }
            if top_tile < 0 {
                top_tile = 0;
            }
            if left_tile >= self.num_tiles_x {
                left_tile = self.num_tiles_x - 1;
            }
            if right_tile >= self.num_tiles_x {
                right_tile = self.num_tiles_x - 1;
            }
            if bottom_tile >= self.num_tiles_y {
                bottom_tile = self.num_tiles_y - 1;
            }
            if top_tile >= self.num_tiles_y {
                top_tile = self.num_tiles_y - 1;
            }

            for x in left_tile..=right_tile {
                for y in bottom_tile..=top_tile {
                    let t = &mut self.tile[(x * Surface::MAX_TILES_Y + y) as usize];
                    if t.num_triangles() < Surface::MAX_TILE_TRIANGLES {
                        t.triangle.push(i as i32);
                    } else {
                        println!("Too many triangles for one tile !");
                    }
                }
            }
        }
    }

    /// Appends the triangles of tile (x, y) to the list; false if they do not fit.
    fn add_tile(&self, x: i32, y: i32, index_list: &mut [i32], num_entries: &mut i32, max_entries: i32) -> bool {
        let t = &self.tile[(x * Surface::MAX_TILES_Y + y) as usize];
        let n = t.num_triangles();
        if *num_entries + n > max_entries {
            return false;
        }
        let at = *num_entries as usize;
        index_list[at..at + n as usize].copy_from_slice(&t.triangle);
        *num_entries += n;
        true
    }

    /// Fills `index_list` with all triangles that may be intersected by the line set with
    /// prepare_intersection() (after prepare_intersections()). Triangles may occur several
    /// times. Returns false when max_entries are not enough; `num_entries` then holds the
    /// entries of the tiles that did fit.
    pub fn get_triangle_list(&self, index_list: &mut [i32], num_entries: &mut i32, max_entries: i32) -> bool {
        *num_entries = 0;
        self.walk_tiles(|x, y| self.add_tile(x, y, index_list, num_entries, max_entries))
    }

    /// The tiles of get_triangle_list() instead of their triangles: `tiles` gets the indices
    /// (into `tile`) of the tiles whose triangles get_triangle_list() lists with the same
    /// max_entries, in its order; returns their number. (A line crosses at most
    /// 2 * MAX_TILES_X tiles.)
    pub fn get_tile_list(&self, tiles: &mut [u16; Surface::MAX_LINE_TILES], max_entries: i32) -> usize {
        let mut num_tiles = 0;
        let mut num_entries = 0;
        self.walk_tiles(|x, y| {
            let index = (x * Surface::MAX_TILES_Y + y) as usize;
            let n = self.tile[index].num_triangles();
            if (num_entries + n > max_entries) || (num_tiles >= Surface::MAX_LINE_TILES) {
                return false;
            }
            num_entries += n;
            tiles[num_tiles] = index as u16;
            num_tiles += 1;
            true
        });
        num_tiles
    }

    /// The triangles of a tile (an index from get_tile_list()).
    #[inline]
    pub fn tile_triangles(&self, tile_index: u16) -> &[i32] {
        &self.tile[tile_index as usize].triangle
    }

    /// Calls add(x, y) for the tiles the line set with prepare_intersection() passes, until it
    /// returns false (then this returns false too): getTriangleList()'s walk.
    fn walk_tiles(&self, mut add: impl FnMut(i32, i32) -> bool) -> bool {
        let q = self.line_point;
        let mut v = self.line_vector;


        if v.y.abs() <= v.x.abs() * self.tile_height / self.tile_width {
            // A rather horizontal intersection line. v must point to the right.
            if v.x < 0.0 {
                v.x = -v.x;
                v.y = -v.y;
            }

            let mut y = q.y + (self.left_border - q.x) * v.y / v.x;
            let delta_y = v.y * self.tile_width / v.x;
            let mut tile_y = double_to_int((y - self.bottom_border) / self.tile_height);

            if v.y > 0.0 {
                let mut next_border_y = self.bottom_border + (tile_y + 1) as f64 * self.tile_height;

                for tile_x in 0..self.num_tiles_x {
                    if (tile_y >= 0) && (tile_y < self.num_tiles_y)
                        && !add(tile_x, tile_y)
                    {
                        return false;
                    }

                    if y + delta_y > next_border_y {
                        tile_y += 1;
                        next_border_y += self.tile_height;

                        if (tile_y >= 0) && (tile_y < self.num_tiles_y)
                            && !add(tile_x, tile_y)
                        {
                            return false;
                        }
                    }

                    y += delta_y;
                }
            } else {
                let mut next_border_y = self.bottom_border + tile_y as f64 * self.tile_height;

                for tile_x in 0..self.num_tiles_x {
                    if (tile_y >= 0) && (tile_y < self.num_tiles_y)
                        && !add(tile_x, tile_y)
                    {
                        return false;
                    }

                    if y + delta_y < next_border_y {
                        tile_y -= 1;
                        next_border_y -= self.tile_height;

                        if (tile_y >= 0) && (tile_y < self.num_tiles_y)
                            && !add(tile_x, tile_y)
                        {
                            return false;
                        }
                    }

                    y += delta_y;
                }
            }
        } else {
            // A rather vertical line. v must point upwards.
            if v.y < 0.0 {
                v.x = -v.x;
                v.y = -v.y;
            }

            let mut x = q.x + (self.bottom_border - q.y) * v.x / v.y;
            let delta_x = v.x * self.tile_height / v.y;
            let mut tile_x = double_to_int((x - self.left_border) / self.tile_width);

            if v.x > 0.0 {
                let mut next_border_x = self.left_border + (tile_x + 1) as f64 * self.tile_width;

                for tile_y in 0..self.num_tiles_y {
                    if (tile_x >= 0) && (tile_x < self.num_tiles_x)
                        && !add(tile_x, tile_y)
                    {
                        return false;
                    }

                    if x + delta_x > next_border_x {
                        tile_x += 1;
                        next_border_x += self.tile_width;

                        if (tile_x >= 0) && (tile_x < self.num_tiles_x)
                            && !add(tile_x, tile_y)
                        {
                            return false;
                        }
                    }

                    x += delta_x;
                }
            } else {
                let mut next_border_x = self.left_border + tile_x as f64 * self.tile_width;

                for tile_y in 0..self.num_tiles_y {
                    if (tile_x >= 0) && (tile_x < self.num_tiles_x)
                        && !add(tile_x, tile_y)
                    {
                        return false;
                    }

                    if x + delta_x < next_border_x {
                        tile_x -= 1;
                        next_border_x -= self.tile_width;

                        if (tile_x >= 0) && (tile_x < self.num_tiles_x)
                            && !add(tile_x, tile_y)
                        {
                            return false;
                        }
                    }

                    x += delta_x;
                }
            }
        }

        true
    }

    /// Prepares the intersection of the surface with the plane through the line Q + t*v in
    /// the xy-plane. Must be called before get_triangle_intersection().
    pub fn prepare_intersection(&mut self, q: Point2D, mut v: Point2D) {
        const EPSILON: f64 = 0.000001;

        // Nothing is tested for the new plane yet.
        self.plane = self.plane.wrapping_add(1);
        if self.plane == 0 {
            // The counter came around: forget the planes of long ago.
            for vs in self.vertex_side.iter_mut() {
                vs.tested_plane = 0;
            }
            for e in self.edge.iter_mut() {
                e.tested_plane = 0;
            }
            self.triangle_plane.fill(0);
            self.plane = 1;
        }

        v.normalize(); // The normalization is important!
        self.line_vector = v;
        self.line_point = q;

        // A unit normal vector, turned 90 degrees to the left of v.
        let n = Point2D::new(-v.y, v.x);

        // The two points at the distance EPSILON left and right of the line at Q.
        self.left_line_point = q + EPSILON * n;
        self.right_line_point = q - EPSILON * n;
    }

    /// The cut of the given triangle with the plane set by prepare_intersection(): the two end
    /// points of the cut line projected onto the plane, and the triangle normal projected onto
    /// the plane; None if the triangle is not cut.
    pub fn get_triangle_intersection(&mut self, index: i32) -> Option<(Point2D, Point2D, Point2D)> {
        let [e0, e1, e2] = self.triangle_edges[index as usize];
        let tv = self.triangle_corners[index as usize];
        debug_assert!((self.triangle[index as usize].edge == [e0, e1, e2]) && (self.triangle[index as usize].vertex == tv));

        // All corners on the same side of the line: no edge is cut.
        let side = self.get_vertex_side(tv[0] as usize);
        if (side != 0) && (self.get_vertex_side(tv[1] as usize) == side) && (self.get_vertex_side(tv[2] as usize) == side) {
            return None;
        }

        let mut num_intersections = 0;
        let mut q = [Point2D::default(); 3];

        if self.get_edge_intersection(e0) {
            q[num_intersections] = self.edge[e0 as usize].intersection;
            num_intersections += 1;
        }
        if self.get_edge_intersection(e1) {
            q[num_intersections] = self.edge[e1 as usize].intersection;
            num_intersections += 1;
        }
        if self.get_edge_intersection(e2) {
            q[num_intersections] = self.edge[e2 as usize].intersection;
            num_intersections += 1;
        }

        if num_intersections < 2 {
            return None;
        }

        // The normal vector of the triangle.
        let v0 = self.position[tv[0] as usize];
        let v1 = self.position[tv[1] as usize];
        let v2 = self.position[tv[2] as usize];

        let normal = cross_product(&(v1 - v0), &(v2 - v0));

        // Its projection onto the plane (lineVector has the length 1).
        let n = Point2D::new(normal.z, normal.x * self.line_vector.x + normal.y * self.line_vector.y);

        if num_intersections == 2 {
            return Some((q[0], q[1], n));
        }

        // Three intersections: take the two farthest apart.
        let l = [(q[0] - q[1]).square_magnitude(), (q[1] - q[2]).square_magnitude(), (q[2] - q[0]).square_magnitude()];

        if (l[0] >= l[1]) && (l[0] >= l[2]) {
            Some((q[0], q[1], n))
        } else if l[1] >= l[2] {
            Some((q[1], q[2], n))
        } else {
            Some((q[2], q[0], n))
        }
    }

    /// As get_triangle_intersection(), but once per plane for each triangle: a triangle that was
    /// asked for with this plane before (a list from get_triangle_list() names a triangle once
    /// for every tile it lies in) gives TriangleCut::Repeat with the note set for its cut.
    pub fn cut_triangle_once(&mut self, index: i32) -> TriangleCut {
        let i = index as usize;
        if self.triangle_plane[i] == self.plane {
            return TriangleCut::Repeat(self.triangle_note[i]);
        }
        self.triangle_plane[i] = self.plane;
        self.triangle_note[i] = false;
        match self.get_triangle_intersection(index) {
            Some((p0, p1, n)) => TriangleCut::First(p0, p1, n),
            None => TriangleCut::None,
        }
    }

    /// The note cut_triangle_once() gives for the repeats of this triangle's cut.
    pub fn note_triangle_cut(&mut self, index: i32, note: bool) {
        self.triangle_note[index as usize] = note;
    }

    /// Is the vertex left (-1), right (+1) or (within EPSILON) on (0) the intersection line?
    /// (Tested once per line.)
    #[inline]
    fn get_vertex_side(&mut self, vi: usize) -> i32 {
        let vs = &mut self.vertex_side[vi];
        if vs.tested_plane != self.plane {
            let lv = self.line_vector;
            let coord = &self.position[vi];
            debug_assert!(*coord == self.vertex[vi].coord || (coord.x.is_nan() || coord.y.is_nan() || coord.z.is_nan()));
            vs.tested_plane = self.plane;
            vs.side = 0;

            let mut w = Point2D::new(coord.x - self.left_line_point.x, coord.y - self.left_line_point.y);
            let mut d = w.x * lv.y - w.y * lv.x;
            if d < 0.0 {
                vs.side = -1;
            }

            w = Point2D::new(coord.x - self.right_line_point.x, coord.y - self.right_line_point.y);
            d = w.x * lv.y - w.y * lv.x;
            if d > 0.0 {
                vs.side = 1;
            }
        }
        vs.side
    }

    /// True if the edge is cut by the intersecting plane (tested once per plane).
    fn get_edge_intersection(&mut self, edge_index: i32) -> bool {
        let ei = edge_index as usize;
        let plane = self.plane;
        if self.edge[ei].tested_plane == plane {
            return self.edge[ei].is_intersected;
        }

        self.edge[ei].tested_plane = plane;

        let v0 = self.edge[ei].vertex[0] as usize;
        let v1 = self.edge[ei].vertex[1] as usize;

        // Is each vertex left (-1), right (+1) or (within EPSILON) on (0) the line?
        let r0 = self.get_vertex_side(v0);
        let r1 = self.get_vertex_side(v1);

        // Test the edge for an intersection.
        self.edge[ei].is_intersected = false;

        if ((r0 >= 0) && (r1 <= 0)) || ((r0 <= 0) && (r1 >= 0)) {
            // The exact intersection of the edge X = P + t*u with the plane.
            const EPSILON: f64 = 0.000001;
            let lv = self.line_vector;

            let p = self.position[v0];
            let u = self.position[v1] - p;

            let r = Point3D::new(p.x - self.line_point.x, p.y - self.line_point.y, p.z);

            let denominator = -u.x * lv.y + u.y * lv.x;

            if denominator != 0.0 {
                // Is the edge parameter d between -EPSILON and 1+EPSILON?
                let d = (-lv.x * r.y + lv.y * r.x) / denominator;
                if (d >= -EPSILON) && (d < 1.0 + EPSILON) {
                    let e = &mut self.edge[ei];
                    e.is_intersected = true;
                    e.intersection.x = (lv.x * (u.y * r.z - u.z * r.y) + lv.y * (u.z * r.x - u.x * r.z)) / denominator;
                    e.intersection.y = (-u.x * r.y + u.y * r.x) / denominator;
                }
            }
        }

        self.edge[ei].is_intersected
    }

    // ------------------------------------------------------------------------
    // Binary vertex files.
    // ------------------------------------------------------------------------

    /// Appends the vertex data of this surface in binary form (native byte order) to a file.
    pub fn append_to_file(&self, file: &mut impl Write) {
        let mut buffer: Vec<u8> = Vec::with_capacity((self.num_ribs * self.num_rib_points * 3 * 8 + 8).max(0) as usize);

        // The grid dimensions.
        buffer.extend_from_slice(&self.num_rib_points.to_ne_bytes());
        buffer.extend_from_slice(&self.num_ribs.to_ne_bytes());

        // The grid points.
        for i in 0..self.num_rib_points {
            for k in 0..self.num_ribs {
                let q = self.get_vertex(k, i);
                buffer.extend_from_slice(&q.x.to_ne_bytes());
                buffer.extend_from_slice(&q.y.to_ne_bytes());
                buffer.extend_from_slice(&q.z.to_ne_bytes());
            }
        }

        if file.write_all(&buffer).is_err() {
            println!("Error in Surface::appendToFile(): WriteFile() failed!");
        }
    }

    /// Reads the vertex data of this surface from a binary file. With `initialize`, the
    /// surface is first initialized with the dimensions read from the file.
    // C++: on a short read the missing values are uninitialized memory; here they are 0.
    pub fn read_from_file(&mut self, file: &mut impl Read, initialize: bool) {
        let mut int_buf = [0u8; 4];
        if file.read_exact(&mut int_buf).is_ok() {
            self.num_rib_points = i32::from_ne_bytes(int_buf);
        }
        if file.read_exact(&mut int_buf).is_ok() {
            self.num_ribs = i32::from_ne_bytes(int_buf);
        }

        if initialize {
            let (r, p) = (self.num_ribs, self.num_rib_points);
            self.init(r, p);
        }
        self.read_vertices_from_file(file);
    }

    fn read_vertices_from_file(&mut self, file: &mut impl Read) {
        let num_numbers = (self.num_ribs * self.num_rib_points * 3).max(0) as usize;
        let mut bytes = vec![0u8; num_numbers * 8];
        if file.read_exact(&mut bytes).is_err() {
            println!("Error in Surface::readFromFile(): ReadFile() failed!");
        }
        let value = |k: usize| f64::from_ne_bytes(bytes[k * 8..k * 8 + 8].try_into().unwrap());

        for i in 0..self.num_rib_points {
            for k in 0..self.num_ribs {
                let a = ((i * self.num_ribs + k) * 3) as usize;
                let q = Point3D::new(value(a), value(a + 1), value(a + 2));
                self.set_vertex(k, i, q);
            }
        }
    }
}
