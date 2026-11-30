// Oracle for the `base` part of the port: Constants, Geometry, Splines, XmlNode/XmlHelper,
// Matrix2x2, TimeFunction, Tube and AudioFile. Each subcommand reads a script of operations
// (whitespace-separated tokens, numbers in a form strtod reads exactly), runs them on the C++
// code and prints one "R ..." line per result, numbers with %.17g. Anything else on stdout is
// the C++ code's own printing.
//   base geometry|splines|matrix|timefn|tube|wavbuf|xmlattr <script>
//   base timefn-test | xml-test | constants
//   base xml <file> <tag> file|string|noerr <out>     parse, dump the tree, write toXmlString to out
//   base xml-format <file>                            XmlHelper::formatXmlString
//   base wav-save <script> <out>  /  base wav-load d|f <file>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <iterator>
#include <algorithm>
#include <cstdint>
#include <exception>

#include "VocalTractLabBackend/Constants.h"
#include "VocalTractLabBackend/Geometry.h"
#include "VocalTractLabBackend/Splines.h"
#include "VocalTractLabBackend/XmlNode.h"
#include "VocalTractLabBackend/XmlHelper.h"
#include "VocalTractLabBackend/XmlExceptions.h"
#include "VocalTractLabBackend/Matrix2x2.h"
#include "VocalTractLabBackend/TimeFunction.h"
#include "VocalTractLabBackend/Tube.h"
#include "VocalTractLabBackend/TubeSequence.h"
#include "VocalTractLabBackend/AudioFile.h"

using namespace std;

static string readFile(const char *path)
{
  ifstream f(path, ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
  stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct In
{
  vector<string> tok;
  size_t i = 0;
  In(const char *path)
  {
    istringstream is(readFile(path));
    string t;
    while (is >> t) { tok.push_back(t); }
  }
  bool more() { return i < tok.size(); }
  string s() { if (i >= tok.size()) { fprintf(stderr, "script ends early\n"); exit(2); } return tok[i++]; }
  double d() { string t = s(); return strtod(t.c_str(), NULL); }
  int n() { string t = s(); return (int)strtol(t.c_str(), NULL, 10); }
  Point2D p2() { double x = d(); double y = d(); return Point2D(x, y); }
  Point3D p3() { double x = d(); double y = d(); double z = d(); return Point3D(x, y, z); }
};

// Output of one result line.
static void R(const char *op) { printf("R %s", op); }
static void D(double x) { printf(" %.17g", x); }
static void B(bool b) { printf(" %d", b ? 1 : 0); }
static void I(long long k) { printf(" %lld", k); }
static void P2(Point2D p) { D(p.x); D(p.y); }
static void P3(Point3D p) { D(p.x); D(p.y); D(p.z); }
static void E() { printf("\n"); }

// ****************************************************************************

static int geometry(In &in)
{
  while (in.more())
  {
    string op = in.s();
    if (op == "p2")
    {
      Point2D P = in.p2(), Q = in.p2();
      double d = in.d(), ang = in.d();
      R("p2");
      P2(P + Q); P2(P - Q); P2(P * d); P2(d * P); P2(P / d); P2(-P);
      B(P == Q); B(P != Q);
      Point2D T;
      T = P; T += Q; P2(T);
      T = P; T -= Q; P2(T);
      T = P; T *= d; P2(T);
      T = P; T /= d; P2(T);
      D(P.magnitude()); D(P.squareMagnitude());
      T = P; P2(T.normalize()); P2(T);
      T = P; P2(T.turnRight()); P2(T);
      T = P; P2(T.turnLeft()); P2(T);
      T = P; T.turn(ang); P2(T);
      D(scalarProduct(P, Q));
      P3(P.toPoint3D());
      T.set(d, ang); P2(T);
      E();
    }
    else if (op == "p2v")
    {
      Point2D P = in.p2();
      Point2D vp = in.p2(), vv = in.p2();
      Point2D A = in.p2();
      Vector2D V(vp, vv);
      R("p2v");
      B(P.isRightFrom(V)); B(P.isLeftFrom(V)); D(P.getDistanceFrom(V));
      Point2D T = P; T.leanOn(V, A); P2(T);
      E();
    }
    else if (op == "p3")
    {
      Point3D P = in.p3(), Q = in.p3();
      double d = in.d();
      Point2D vp = in.p2(), vv = in.p2();
      Vector2D V(vp, vv);
      R("p3");
      P3(P + Q); P3(P - Q); P3(P * d); P3(d * P); P3(P / d); P3(-P);
      B(P == Q); B(P != Q);
      Point3D T;
      T = P; T += Q; P3(T);
      T = P; T -= Q; P3(T);
      T = P; T *= d; P3(T);
      T = P; T /= d; P3(T);
      D(P.magnitude());
      T = P; P3(T.normalize()); P3(T);
      P2(P.toPoint2D());
      B(P.isRightFrom(V));
      D(scalarProduct(P, Q));
      P3(crossProduct(P, Q));
      T.set(d, d, d); P3(T);
      E();
    }
    else if (op == "v2")
    {
      Point2D P = in.p2(), v = in.p2();
      Point2D Bp = in.p2(), w = in.p2();
      Point2D L0 = in.p2(), L1 = in.p2();
      Point3D M0 = in.p3(), M1 = in.p3();
      double t = in.d();
      Vector2D V(P, v);
      R("v2");
      double tt = -7.0; bool ok = true;
      P2(V.getIntersection(Vector2D(Bp, w), tt)); D(tt);
      tt = -7.0; ok = true;
      P2(V.getIntersection(Line2D(L0, L1), tt, ok)); D(tt); B(ok);
      tt = -7.0; ok = true;
      P3(V.getIntersection(Line3D(M0, M1), tt, ok)); D(tt); B(ok);
      P2(V.getPoint(t)); D(V.getLength(t)); B(V.isNotNull());
      Vector2D W = V; W.normalize(); P2(W.P); P2(W.v);
      Vector2D Z; P2(Z.P); P2(Z.v);
      Z.set(Bp, w); P2(Z.P); P2(Z.v);
      Z = V; P2(Z.P); P2(Z.v);
      E();
    }
    else if (op == "l2")
    {
      Point2D A0 = in.p2(), A1 = in.p2();
      Point2D Bp = in.p2(), w = in.p2();
      Point2D L0 = in.p2(), L1 = in.p2();
      double t = in.d();
      Point2D Q = in.p2();
      Line2D L(A0, A1);
      R("l2");
      double tt = -7.0; bool ok = true;
      P2(L.getIntersection(Vector2D(Bp, w), tt, ok)); D(tt); B(ok);
      tt = -7.0; ok = true;
      P2(L.getIntersection(Line2D(L0, L1), tt, ok)); D(tt); B(ok);
      P2(L.getPoint(t)); D(L.getLength()); B(L.encloses(Q));
      Line2D Z; P2(Z.P[0]); P2(Z.P[1]);
      Z.set(L0, L1); P2(Z.P[0]); P2(Z.P[1]);
      E();
    }
    else if (op == "l3")
    {
      Point3D A0 = in.p3(), A1 = in.p3();
      Point2D Bp = in.p2(), w = in.p2();
      double t = in.d();
      Line3D L(A0, A1);
      R("l3");
      double tt = -7.0; bool ok = true;
      P3(L.getIntersection(Vector2D(Bp, w), tt, ok)); D(tt); B(ok);
      P3(L.getPoint(t)); D(L.getLength());
      Line3D Z; P3(Z.P[0]); P3(Z.P[1]);
      Z.set(A1, A0); P3(Z.P[0]); P3(Z.P[1]);
      E();
    }
    else if (op == "circ")
    {
      Point2D M = in.p2();
      double r = in.d(), a0 = in.d(), a1 = in.d(), ang = in.d();
      Point2D P = in.p2(), v = in.p2();
      Point2D L0 = in.p2(), L1 = in.p2();
      Point2D H = in.p2();
      Point2D KM = in.p2();
      double Kr = in.d(), b0 = in.d(), b1 = in.d();
      Circle C(M, r);
      R("circ");
      D(C.getLength());
      C.setValidArc(a0, a1);
      D(C.arcAngle[0]); D(C.arcAngle[1]);
      D(C.getLength()); D(C.getLength(b0, b1));
      P2(C.getPoint(ang));
      Vector2D N = C.getNormal(ang); P2(N.P); P2(N.v);
      double ia = -7.0; bool ok = true;
      P2(C.getIntersection(Vector2D(P, v), ia, ok)); D(ia); B(ok);
      ia = -7.0; ok = true;
      P2(C.getIntersection(Line2D(L0, L1), ia, ok)); D(ia); B(ok);
      D(C.getTangentContactAngle(H, false)); D(C.getTangentContactAngle(H, true));
      D(C.getBend());
      B(C.isIncluding(H)); B(C.isIncluding(Line2D(L0, L1))); B(C.hasIntersectionWith(Line2D(L0, L1)));
      Line2D T = C.getCommonLeftTangentWith(Circle(KM, Kr)); P2(T.P[0]); P2(T.P[1]);
      D(getCircleTangent(H, M, r, false)); D(getCircleTangent(H, M, r, true));
      Circle Z; P2(Z.M); D(Z.r); D(Z.arcAngle[0]); D(Z.arcAngle[1]);
      E();
    }
    else if (op == "ell")
    {
      Point2D M = in.p2();
      double hw = in.d(), hh = in.d();
      double t1 = in.d(), t2 = in.d(), t3 = in.d(), ang = in.d();
      Point2D H = in.p2(), Cc = in.p2();
      double a = in.d(), b = in.d();
      Ellipse2D El(M, hw, hh);
      R("ell");
      P2(El.M); D(El.halfWidth); D(El.halfHeight);
      P2(El.getPoint(ang)); D(El.getPerimeter());
      D(El.getAngle(t1)); D(El.getAngle(t2)); D(El.getAngle(t3));
      D(getEllipseTangent(H, Cc, a, b, false)); D(getEllipseTangent(H, Cc, a, b, true));
      Ellipse2D Z; D(Z.getPerimeter()); D(Z.getAngle(t1));
      Z.set(Cc, a, b); D(Z.getPerimeter()); D(Z.getAngle(t2));
      E();
    }
    else { fprintf(stderr, "geometry: unknown op %s\n", op.c_str()); return 2; }
  }
  return 0;
}

// ****************************************************************************

static vector<Point2D> readP2s(In &in, int count)
{
  vector<Point2D> v;
  for (int i = 0; i < count; i++) { v.push_back(in.p2()); }
  return v;
}

static vector<Point3D> readP3s(In &in, int count)
{
  vector<Point3D> v;
  for (int i = 0; i < count; i++) { v.push_back(in.p3()); }
  return v;
}

static vector<double> readDs(In &in, int count)
{
  vector<double> v;
  for (int i = 0; i < count; i++) { v.push_back(in.d()); }
  return v;
}

// The number of points that follow a count n in the script.
static int given(int n) { return n < 0 ? 0 : (n > MAX_SPLINE_POINTS ? MAX_SPLINE_POINTS : n); }

static int splines(In &in)
{
  LineStrip2D *l2 = new LineStrip2D();
  Spline3D *c3[3] = { new Spline3D(), new BezierCurve3D(), new LineStrip3D() };

  while (in.more())
  {
    string op = in.s();
    if (op == "new2")
    {
      delete l2; l2 = new LineStrip2D();
      R("new2"); I(l2->getNumPoints()); E();
    }
    else if (op == "new2p")
    {
      int n = in.n();
      vector<Point2D> p = readP2s(in, given(n));
      delete l2; l2 = new LineStrip2D(n, p.data());
      R("new2p"); I(l2->getNumPoints()); E();
    }
    else if (op == "l2")
    {
      string f = in.s();
      if (f == "set") { int n = in.n(); vector<Point2D> p = readP2s(in, given(n)); l2->setPoints(n, p.data()); R("set"); I(l2->getNumPoints()); E(); }
      else if (f == "setnull") { int n = in.n(); l2->setPoints(n, NULL); R("setnull"); I(l2->getNumPoints()); E(); }
      else if (f == "reset") { int n = in.n(); l2->reset(n); R("reset"); I(l2->getNumPoints()); E(); }
      else if (f == "setp") { int i = in.n(); Point2D p = in.p2(); l2->setPoint(i, p); R("setp"); I(l2->getNumPoints()); E(); }
      else if (f == "add") { Point2D p = in.p2(); l2->addPoint(p); R("add"); I(l2->getNumPoints()); E(); }
      else if (f == "del") { l2->delPoint(); R("del"); I(l2->getNumPoints()); E(); }
      else if (f == "pt") { double t = in.d(); R("pt"); P2(l2->getPoint(t)); E(); }
      else if (f == "fv") { double x = in.d(); R("fv"); D(l2->getFunctionValue(x)); E(); }
      else if (f == "tan") { double t = in.d(); R("tan"); P2(l2->getTangent(t)); E(); }
      else if (f == "cp") { int i = in.n(); R("cp"); D(l2->getCurveParam(i)); E(); }
      else if (f == "ctl") { int i = in.n(); R("ctl"); P2(l2->getControlPoint(i)); E(); }
      else if (f == "ci" || f == "fi" || f == "si")
      {
        Point2D Q = in.p2(), v = in.p2();
        double t = -7.0; Point2D X(-7.0, -7.0); bool ok;
        if (f == "ci") { ok = l2->getClosestIntersection(Q, v, t, X); }
        else if (f == "fi") { ok = l2->getFirstIntersection(Q, v, t, X); }
        else { ok = l2->getSpecialIntersection(Q, v, t, X); }
        R(f.c_str()); B(ok); D(t); P2(X); E();
      }
      else { fprintf(stderr, "splines: unknown l2 op %s\n", f.c_str()); return 2; }
    }
    else if (op == "new3" || op == "new3p" || op == "new3w")
    {
      int k = in.n();
      Spline3D *c = NULL;
      if (op == "new3")
      {
        c = (k == 0) ? new Spline3D() : (k == 1) ? (Spline3D *)new BezierCurve3D() : (Spline3D *)new LineStrip3D();
      }
      else
      {
        int n = in.n();
        vector<Point3D> p = readP3s(in, given(n));
        if (op == "new3p")
        {
          c = (k == 0) ? new Spline3D(n, p.data()) : (k == 1) ? (Spline3D *)new BezierCurve3D(n, p.data()) :
            (Spline3D *)new LineStrip3D(n, p.data());
        }
        else
        {
          vector<double> w = readDs(in, given(n));
          c = (k == 0) ? new Spline3D(n, p.data(), w.data()) : (Spline3D *)new BezierCurve3D(n, p.data(), w.data());
        }
      }
      delete c3[k]; c3[k] = c;
      R(op.c_str()); I(c->getNumPoints()); E();
    }
    else if (op == "c3")
    {
      int k = in.n();
      Spline3D *c = c3[k];
      string f = in.s();
      if (f == "set") { int n = in.n(); vector<Point3D> p = readP3s(in, given(n)); c->setPoints(n, p.data()); R("set"); I(c->getNumPoints()); E(); }
      else if (f == "setw") { int n = in.n(); vector<Point3D> p = readP3s(in, given(n)); vector<double> w = readDs(in, given(n)); c->setPoints(n, p.data(), w.data()); R("setw"); I(c->getNumPoints()); E(); }
      else if (f == "setnull") { int n = in.n(); c->setPoints(n, NULL); R("setnull"); I(c->getNumPoints()); E(); }
      else if (f == "setnullw") { int n = in.n(); vector<Point3D> p = readP3s(in, given(n)); c->setPoints(n, p.data(), NULL); R("setnullw"); I(c->getNumPoints()); E(); }
      else if (f == "reset") { int n = in.n(); c->reset(n); R("reset"); I(c->getNumPoints()); E(); }
      else if (f == "setp") { int i = in.n(); Point3D p = in.p3(); double w = in.d(); c->setPoint(i, p, w); R("setp"); I(c->getNumPoints()); E(); }
      else if (f == "add") { Point3D p = in.p3(); double w = in.d(); c->addPoint(p, w); R("add"); I(c->getNumPoints()); E(); }
      else if (f == "pt") { double t = in.d(); R("pt"); P3(c->getPoint(t)); E(); }
      else if (f == "tan") { double t = in.d(); R("tan"); P3(c->getTangent(t)); E(); }
      else if (f == "up") { double t = in.d(); R("up"); D(c->getUniformParam(t)); E(); }
      else if (f == "is")
      {
        Point3D pp = in.p3(), pn = in.p3();
        double t0 = in.d(), t1 = in.d();
        R("is"); D(c->getIntersection(pp, pn, t0, t1)); E();
      }
      else if (f == "ctl")
      {
        int i = in.n();
        double w = -7.0;
        R("ctl"); P3(c->getControlPoint(i)); P3(c->getControlPoint(i, w)); D(w); E();
      }
      else if (f == "cp") { int i = in.n(); R("cp"); D(((LineStrip3D *)c)->getCurveParam(i)); E(); }
      else if (f == "is2")
      {
        Point3D pp = in.p3(), pn = in.p3();
        R("is2"); D(((LineStrip3D *)c)->getIntersection(pp, pn)); E();
      }
      else { fprintf(stderr, "splines: unknown c3 op %s\n", f.c_str()); return 2; }
    }
    else { fprintf(stderr, "splines: unknown op %s\n", op.c_str()); return 2; }
  }
  return 0;
}

// ****************************************************************************

static ComplexValue readC(In &in) { double re = in.d(); double im = in.d(); return ComplexValue(re, im); }
static void C(ComplexValue c) { D(c.real()); D(c.imag()); }
static void M(const Matrix2x2 &m) { C(m.A); C(m.B); C(m.C); C(m.D); }

static int matrix(In &in)
{
  while (in.more())
  {
    string op = in.s();
    if (op != "m") { fprintf(stderr, "matrix: unknown op %s\n", op.c_str()); return 2; }
    ComplexValue a = readC(in), b = readC(in), c = readC(in), d = readC(in);
    ComplexValue e = readC(in), f = readC(in), g = readC(in), h = readC(in);
    Matrix2x2 x(a, b, c, d), y(e, f, g, h);
    R("m");
    C(a * e); C(a + e); C(a - e); C(-a);
    { ComplexValue t = a; t *= e; C(t); t = a; t += e; C(t); t = a; t -= e; C(t); }
    M(x * y); M(x + y);
    { Matrix2x2 z = x; z *= y; M(z); }
    { Matrix2x2 z = x; z += y; M(z); }
    { Matrix2x2 z = x; z.invert(); M(z); }
    { Matrix2x2 z = x; z.unitMatrix(); M(z); }
    { Matrix2x2 z; M(z); z = y; M(z); }
    E();
  }
  return 0;
}

// ****************************************************************************

static int timefn(In &in)
{
  while (in.more())
  {
    string op = in.s();
    if (op != "tf" && op != "tfv") { fprintf(stderr, "timefn: unknown op %s\n", op.c_str()); return 2; }
    int n = in.n();
    vector<TimeFunction::Node> nodes;
    for (int i = 0; i < n; i++) { TimeFunction::Node nd; nd.time = in.d(); nd.value = in.d(); nodes.push_back(nd); }
    int m = in.n();
    vector<double> xs = readDs(in, m);
    TimeFunction func;
    bool ok = (op == "tf") ? func.setNodes(nodes.data(), n) : func.setNodes(nodes);
    vector<TimeFunction::Node> got;
    func.getNodes(got);
    R(op.c_str()); B(ok); I((long long)got.size());
    for (size_t i = 0; i < got.size(); i++) { D(got[i].time); D(got[i].value); }
    for (int i = 0; i < m; i++) { D(func.getValue(xs[i])); }
    E();
  }
  return 0;
}

// ****************************************************************************

static void dumpTube(Tube &t)
{
  for (int i = 0; i < Tube::NUM_SECTIONS; i++)
  {
    Tube::Section *s = t.section[i];
    D(s->pos_cm); D(s->area_cm2); D(s->length_cm); D(s->volume_cm3);
    D(s->wallMass_cgs); D(s->wallStiffness_cgs); D(s->wallResistance_cgs); I((int)s->articulator);
  }
  D(t.teethPosition_cm); D(t.aspirationStrength_dB); D(t.tongueTipSideElevation); D(t.getVelumOpening_cm2());
  double a, b, c, d;
  t.getStaticTubeDimensions(a, b, c, d);
  D(a); D(b); D(c); D(d);
}

static int tube(In &in)
{
  const int NT = 4;
  Tube *tubes[NT];
  for (int i = 0; i < NT; i++) { tubes[i] = new Tube(); }

  while (in.more())
  {
    string op = in.s();
    int k = in.n();
    Tube &t = *tubes[k];
    if (op == "new") { delete tubes[k]; tubes[k] = new Tube(); }
    else if (op == "pmg")
    {
      double l[Tube::NUM_PHARYNX_MOUTH_SECTIONS], a[Tube::NUM_PHARYNX_MOUTH_SECTIONS];
      Tube::Articulator art[Tube::NUM_PHARYNX_MOUTH_SECTIONS];
      for (int i = 0; i < Tube::NUM_PHARYNX_MOUTH_SECTIONS; i++) { l[i] = in.d(); }
      for (int i = 0; i < Tube::NUM_PHARYNX_MOUTH_SECTIONS; i++) { a[i] = in.d(); }
      for (int i = 0; i < Tube::NUM_PHARYNX_MOUTH_SECTIONS; i++) { art[i] = (Tube::Articulator)in.n(); }
      double inc = in.d(), tts = in.d();
      t.setPharynxMouthGeometry(l, a, art, inc, tts);
    }
    else if (op == "gg") { double l[2], a[2]; l[0] = in.d(); l[1] = in.d(); a[0] = in.d(); a[1] = in.d(); t.setGlottisGeometry(l, a); }
    else if (op == "ga") { t.setGlottisArea(in.d()); }
    else if (op == "velum") { t.setVelumOpening(in.d()); }
    else if (op == "asp") { t.setAspirationStrength(in.d()); }
    else if (op == "sub") { t.initSubglottalCavity(in.d()); }
    else if (op == "subd") { t.initSubglottalCavity(); }
    else if (op == "nasal") { t.initNasalCavity(in.d()); }
    else if (op == "nasald") { t.initNasalCavity(); }
    else if (op == "fossa") { double l = in.d(); double v = in.d(); t.initPiriformFossa(l, v); }
    else if (op == "fossad") { t.initPiriformFossa(); }
    else if (op == "reset") { t.resetDynamicPart(); }
    else if (op == "calc") { t.calcPositions(); }
    else if (op == "interp") { int l = in.n(); int r = in.n(); double ratio = in.d(); t.interpolate(tubes[l], tubes[r], ratio); }
    else if (op == "assign") { int j = in.n(); t = *tubes[j]; }
    else if (op == "eq") { int j = in.n(); R("eq"); B(t == *tubes[j]); B(t != *tubes[j]); E(); continue; }
    else if (op == "print") { printf("P begin\n"); t.print(); printf("P end\n"); continue; }
    else { fprintf(stderr, "tube: unknown op %s\n", op.c_str()); return 2; }
    R(op.c_str()); dumpTube(*tubes[k]); E();
  }
  return 0;
}

// ****************************************************************************

template <class T>
static int wavSave(In &in, const char *out)
{
  string fmt = in.s();
  int bitDepth = in.n();
  long sampleRate = strtol(in.s().c_str(), NULL, 10);
  int numChannels = in.n();
  int numSamples = in.n();
  AudioFile<T> a;
  a.setAudioBufferSize(numChannels, numSamples);
  for (int c = 0; c < numChannels; c++)
  {
    for (int i = 0; i < numSamples; i++) { a.samples[c][i] = (T)in.d(); }
  }
  a.setBitDepth(bitDepth);
  a.setSampleRate((uint32_t)sampleRate);
  bool ok = (fmt == "wave") ? a.save(out) : (fmt == "aiff") ? a.save(out, AudioFileFormat::Aiff) :
    a.save(out, AudioFileFormat::Error);
  R("save"); B(ok); E();
  a.printSummary();
  return 0;
}

template <class T>
static int wavLoad(const char *path)
{
  AudioFile<T> a;
  bool ok = a.load(path);
  R("load"); B(ok); I(a.getNumChannels()); I(a.getNumSamplesPerChannel()); I(a.getSampleRate()); I(a.getBitDepth());
  D(a.getLengthInSeconds()); B(a.isMono()); B(a.isStereo());
  for (int c = 0; c < a.getNumChannels(); c++)
  {
    for (size_t i = 0; i < a.samples[c].size(); i++) { D((double)a.samples[c][i]); }
  }
  E();
  return 0;
}

static int wavBuf(In &in)
{
  AudioFile<double> a;
  while (in.more())
  {
    string op = in.s();
    if (op == "size") { int c = in.n(); int n = in.n(); a.setAudioBufferSize(c, n); }
    else if (op == "nspc") { a.setNumSamplesPerChannel(in.n()); }
    else if (op == "nch") { a.setNumChannels(in.n()); }
    else if (op == "fill") { double v = in.d(); for (auto &ch : a.samples) for (auto &s : ch) { s = v; v += 1.0; } }
    else if (op == "grow") { int c = in.n(); int n = in.n(); a.samples[c].resize(a.samples[c].size() + n, 9.0); }
    else if (op == "buf")
    {
      int c = in.n(); int n = in.n();
      AudioFile<double>::AudioBuffer b(c, vector<double>(n));
      for (int k = 0; k < c; k++) for (int i = 0; i < n; i++) { b[k][i] = in.d(); }
      R("bufok"); B(a.setAudioBuffer(b)); E();
    }
    else { fprintf(stderr, "wavbuf: unknown op %s\n", op.c_str()); return 2; }
    R(op.c_str()); I(a.getNumChannels()); I(a.getNumSamplesPerChannel());
    for (auto &ch : a.samples) { I((long long)ch.size()); for (auto s : ch) { D(s); } }
    E();
  }
  return 0;
}

// ****************************************************************************

// A string as "<length>:<bytes>", so any content survives the comparison.
static void S(const string &s) { printf(" %zu:", s.size()); fwrite(s.data(), 1, s.size(), stdout); }

// A double as its bits (NaN as nan or -nan, whatever its payload).
static void hexd(double v)
{
  if (std::isnan(v)) { printf(" %s", signbit(v) ? "-nan" : "nan"); }
  else { uint64_t bits; memcpy(&bits, &v, 8); printf(" %016llx", (unsigned long long)bits); }
}

static void attrDouble(XmlNode *n, const string &name)
{
  try
  {
    double v = n->getAttributeDouble(name);
    printf(" D"); hexd(v);
  }
  catch (XmlBadAttribute &e) { printf(" Dbad"); }
  catch (XmlAttributeNotFound &e) { printf(" Dmissing"); }
}

static void attrInt(XmlNode *n, const string &name)
{
  try { printf(" I%d", n->getAttributeInt(name)); }
  catch (XmlBadAttribute &e) { printf(" Ibad"); }
  catch (XmlAttributeNotFound &e) { printf(" Imissing"); }
}

static void attrString(XmlNode *n, const string &name)
{
  try { string s = n->getAttributeString(name); printf(" T"); S(s); }
  catch (XmlAttributeNotFound &e) { printf(" Tmissing"); }
}

static void dumpNode(XmlNode *n, int depth)
{
  printf("N %d %d", (int)n->type, depth); S(n->name); S(n->text);
  printf(" %zu %zu %zu\n", n->attribute.size(), n->child.size(), n->childElement.size());
  for (size_t i = 0; i < n->attribute.size(); i++)
  {
    const string &name = n->attribute[i].name;
    printf("@"); S(name); S(n->attribute[i].value);
    printf(" %d", n->hasAttribute(name) ? 1 : 0);
    attrInt(n, name); attrDouble(n, name); attrString(n, name);
    printf("\n");
  }
  if (n->type == XmlNode::ELEMENT)
  {
    printf("@missing %d", n->hasAttribute("zz-missing") ? 1 : 0);
    attrInt(n, "zz-missing"); attrDouble(n, "zz-missing"); attrString(n, "zz-missing");
    try { double v; XmlHelper::readAttribute(n, "zz-missing", v); }
    catch (std::string &st) { S(st); }
    printf("\n");
    // The child elements by name, with indices beyond the last.
    vector<string> names;
    for (size_t i = 0; i < n->childElement.size(); i++)
    {
      if (find(names.begin(), names.end(), n->childElement[i]->name) == names.end()) { names.push_back(n->childElement[i]->name); }
    }
    names.push_back("zz-none");
    for (size_t k = 0; k < names.size(); k++)
    {
      int count = n->numChildElements(names[k]);
      printf("#"); S(names[k]); printf(" %d", count);
      for (int i = -1; i <= count; i++)
      {
        XmlNode *c = n->getChildElement(names[k], i);
        if (c == NULL) { printf(" NULL"); } else { printf(" %d", (int)c->attribute.size()); S(c->name); }
      }
      try { XmlNode *c = XmlHelper::getChildNode(n, names[k].c_str(), count); printf(" ok"); S(c->name); }
      catch (std::string &st) { S(st); }
      if (count > 0)
      {
        XmlNode *c = XmlHelper::getChildNode(n, names[k].c_str(), 0);
        printf(" first"); S(c->name);
      }
      printf("\n");
    }
    // XmlHelper::readAttribute on every attribute.
    for (size_t i = 0; i < n->attribute.size(); i++)
    {
      const char *name = n->attribute[i].name.c_str();
      printf("H");
      try { double v = -7.0; XmlHelper::readAttribute(n, name, v); hexd(v); }
      catch (std::string &st) { S(st); } catch (std::exception &e) { printf(" exc"); S(e.what()); }
      try { int v = -7; XmlHelper::readAttribute(n, name, v); printf(" %d", v); }
      catch (std::string &st) { S(st); } catch (std::exception &e) { printf(" exc"); S(e.what()); }
      try { string v; XmlHelper::readAttribute(n, name, v); S(v); }
      catch (std::string &st) { S(st); } catch (std::exception &e) { printf(" exc"); S(e.what()); }
      printf("\n");
    }
  }
  for (size_t i = 0; i < n->child.size(); i++) { dumpNode(n->child[i], depth + 1); }
}

static int xml(const char *file, const char *tag, const string &mode, const char *out)
{
  vector<XmlError> errors;
  XmlNode *root;
  if (mode == "file") { root = xmlParseFile(file, tag, &errors); }
  else if (mode == "string") { root = xmlParseString(readFile(file), tag, &errors); }
  else { root = xmlParseString(readFile(file), tag); }
  printf("E %zu\n", errors.size());
  for (size_t i = 0; i < errors.size(); i++) { printf("e %d %d", errors[i].line, errors[i].column); S(errors[i].text); printf("\n"); }
  printf("X\n");
  xmlPrintErrors(errors);
  printf("X\n");
  if (root == NULL) { printf("NULL\n"); remove(out); return 0; }
  dumpNode(root, 0);
  string s = root->toXmlString();
  ofstream o(out, ios::binary);
  o << s;
  delete root;
  return 0;
}

static int xmlFormat(const char *file)
{
  try { string s = XmlHelper::formatXmlString(readFile(file)); printf("OK"); S(s); printf("\n"); }
  catch (std::exception &e) { printf("EXC"); S(e.what()); printf("\n"); }
  return 0;
}

// Each line of the file is an attribute value, read with every getter.
static int xmlAttr(const char *file)
{
  string all = readFile(file);
  istringstream is(all);
  string line;
  while (getline(is, line))
  {
    XmlNode n(XmlNode::ELEMENT, NULL);
    n.name = "a";
    XmlAttribute att; att.name = "v"; att.value = line;
    n.attribute.push_back(att);
    printf("A"); S(line);
    attrInt(&n, "v"); attrDouble(&n, "v"); attrString(&n, "v");
    try { double v = -7.0; XmlHelper::readAttribute(&n, "v", v); }
    catch (std::exception &e) { printf(" exc"); S(e.what()); }
    try { int v = -7; XmlHelper::readAttribute(&n, "v", v); }
    catch (std::exception &e) { printf(" exc"); S(e.what()); }
    printf("\n");
  }
  // The exceptions' messages.
  printf("W"); S(XmlException().what()); S(XmlException("msg").what()); S(XmlBadAttribute().what()); printf("\n");
  return 0;
}

// ****************************************************************************

int main(int argc, char **argv)
{
  if (argc < 2) { fprintf(stderr, "usage: base <command> ...\n"); return 2; }
  string cmd = argv[1];
  if (cmd == "constants")
  {
    R("constants");
    D(STATIC_PRESSURE_CGS); D(AMBIENT_DENSITY_CGS); D(ADIABATIC_CONSTANT); D(SOUND_VELOCITY_CGS);
    D(AIR_VISCOSITY_CGS); D(SPECIFIC_HEAT_CGS); D(HEAT_CONDUCTION_CGS); D(CRITICAL_REYNOLDS_NUMBER);
    I(SAMPLING_RATE); D(SYNTHETIC_SPEECH_BANDWIDTH_HZ); D(M_PI);
    I(MAX_SPLINE_POINTS); I(MAX_SPLINE_SEGMENTS); I(NUM_ELLIPSE_PROPS);
    I(Tube::NUM_TRACHEA_SECTIONS); I(Tube::NUM_GLOTTIS_SECTIONS); I(Tube::NUM_PHARYNX_SECTIONS);
    I(Tube::NUM_MOUTH_SECTIONS); I(Tube::NUM_PHARYNX_MOUTH_SECTIONS); I(Tube::NUM_NOSE_SECTIONS);
    I(Tube::NUM_SINUS_SECTIONS); I(Tube::NUM_FOSSA_SECTIONS); I(Tube::NUM_SECTIONS);
    I(Tube::FIRST_TRACHEA_SECTION); I(Tube::FIRST_GLOTTIS_SECTION); I(Tube::LOWER_GLOTTIS_SECTION);
    I(Tube::UPPER_GLOTTIS_SECTION); I(Tube::FIRST_PHARYNX_SECTION); I(Tube::FIRST_MOUTH_SECTION);
    I(Tube::FIRST_NOSE_SECTION); I(Tube::FIRST_FOSSA_SECTION); I(Tube::FIRST_SINUS_SECTION);
    I(Tube::LAST_TRACHEA_SECTION); I(Tube::LAST_PHARYNX_SECTION); I(Tube::LAST_MOUTH_SECTION);
    I(Tube::LAST_NOSE_SECTION); I(Tube::LAST_FOSSA_SECTION); I(Tube::LAST_SINUS_SECTION);
    I(Tube::FOSSA_COUPLING_SECTION);
    for (int i = 0; i < Tube::NUM_SINUS_SECTIONS; i++) { I(Tube::SINUS_COUPLING_SECTION[i]); }
    D(Tube::STANDARD_WALL_MASS_CGS); D(Tube::STANDARD_WALL_RESISTANCE_CGS); D(Tube::STANDARD_WALL_STIFFNESS_CGS);
    D(Tube::MIN_AREA_CM2); D(Tube::DEFAULT_ASPIRATION_STRENGTH_DB); D(Tube::DEFAULT_SUBGLOTTAL_CAVITY_LENGTH_CM);
    D(Tube::DEFAULT_NASAL_CAVITY_LENGTH_CM); D(Tube::DEFAULT_PIRIFORM_FOSSA_LENGTH_CM);
    D(Tube::DEFAULT_PIRIFORM_FOSSA_VOLUME_CM3);
    I(Tube::NUM_ARTICULATORS);
    for (int i = 0; i < Tube::NUM_ARTICULATORS; i++) { I(Tube::ARTICULATOR_LETTER[i]); }
    E();
    return 0;
  }
  if (cmd == "timefn-test") { TimeFunction::test(); return 0; }
  if (cmd == "xml-test") { xmlTest(); return 0; }
  if (cmd == "xml" && argc == 6) { return xml(argv[2], argv[3], argv[4], argv[5]); }
  if (cmd == "xml-format" && argc == 3) { return xmlFormat(argv[2]); }
  if (cmd == "xmlattr" && argc == 3) { return xmlAttr(argv[2]); }
  if (cmd == "wav-load" && argc == 4) { return argv[2][0] == 'f' ? wavLoad<float>(argv[3]) : wavLoad<double>(argv[3]); }
  if (argc < 3) { fprintf(stderr, "base %s: missing script\n", cmd.c_str()); return 2; }
  In in(argv[2]);
  if (cmd == "geometry") { return geometry(in); }
  if (cmd == "splines") { return splines(in); }
  if (cmd == "matrix") { return matrix(in); }
  if (cmd == "timefn") { return timefn(in); }
  if (cmd == "tube") { return tube(in); }
  if (cmd == "wavbuf") { return wavBuf(in); }
  if (cmd == "wav-save" && argc == 4)
  {
    string type = in.s();
    return type == "f" ? wavSave<float>(in, argv[3]) : wavSave<double>(in, argv[3]);
  }
  fprintf(stderr, "base: unknown command %s\n", cmd.c_str());
  return 2;
}
