// Oracle for the `glottis` part of the port: Glottis, GlottisFactory, GeometricGlottis,
// TriangularGlottis and TwoMassModel.
//   glottis run <script> <outdir>
// The script is a list of operations on one current glottis model (whitespace-separated tokens;
// numbers in a form strtod reads exactly; names with '_' for ' '). Each operation that reports
// prints one "R ..." line (numbers with %.17g, strings in quotes). The time steps of `chunk` are
// written as raw doubles (little-endian, as the machine stores them) to <outdir>/trace.bin,
// since they are millions of numbers; written XML and printed rows go to files in <outdir>.
// The C++ code's own printing goes to stderr. A factory that throws std::invalid_argument
// reports "exc" and the message, one that throws an XML exception "xmlexc".
//
// Operations:
//   new t                    makeGlottis(GlottisModel t)
//   byname name              makeGlottis(name)
//   speaker file k           the k-th child of <glottis_models> in a speaker file, by makeGlottis(xml)
//   node file tag how [arg]  root <tag> of a file: how 0 makeGlottis(xml), 1 makeGlottis(name arg, xml),
//                            2 makeGlottis(GlottisModel arg, xml)
//   read file tag            readFromXml on the current model
//   dump | tube | unsaved | clear | calc | reset | restrict | store | restore
//   setcp n v... | setsp n v... | setrange kind i min max neutral (kind 0 static, 1 control)
//   editshape k i v | addshape name n v... | renameshape k name | delshape k | getshape name
//   xml indent selected file | xmlop file | names file | values file v0..v8
//   dt v | synthreset | target n v... | targetshape name
//   chunk n mode args...     Synthesizer::add for the glottis: n samples from the previous target to
//                            the new one; pressures: mode 0 steady p0..p3, 1 ramp a0..a3 b0..b3,
//                            2 random seed lo0 hi0 .. lo3 hi3 (splitmix64), 3 feedback s3
//   inc p0 p1 p2 p3          one incTime, then the state
//   tension f0 | lt q | ocd | contact b0 b1 f0 f1 length thickness   (two-mass / triangular)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <exception>
#include <map>
#include <stdexcept>
#include <unistd.h>

// The models' private state is read for the comparison.
#define private public
#define protected public

#include "VocalTractLabBackend/Constants.h"
#include "VocalTractLabBackend/XmlNode.h"
#include "VocalTractLabBackend/Glottis.h"
#include "VocalTractLabBackend/GlottisFactory.h"
#include "VocalTractLabBackend/GeometricGlottis.h"
#include "VocalTractLabBackend/TriangularGlottis.h"
#include "VocalTractLabBackend/TwoMassModel.h"

#undef private
#undef protected

using namespace std;

static string readFile(const char *path)
{
  ifstream f(path, ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
  stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static void writeFile(const string &path, const string &text)
{
  ofstream f(path, ios::binary);
  f << text;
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
  // A name: '_' stands for ' '.
  string name() { string t = s(); for (char &c : t) { if (c == '_') c = ' '; } return t; }
  double d() { string t = s(); return strtod(t.c_str(), NULL); }
  int n() { string t = s(); return (int)strtol(t.c_str(), NULL, 10); }
};

// The reported lines go to stdout; the C++ code's own printing is sent to stderr, since it
// prints the dangling what() of XmlAttributeNotFound (bytes that are not text).
static FILE *out = NULL;
static void R(const char *op) { fprintf(out, "R %s", op); }
static void D(double x) { fprintf(out, " %.17g", x); }
static void I(long long k) { fprintf(out, " %lld", k); }
static void S(const string &s) { fprintf(out, " \"%s\"", s.c_str()); }
static void E() { fprintf(out, "\n"); }

static FILE *traceFile = NULL;
static void T(double x) { fwrite(&x, sizeof(double), 1, traceFile); }

// ****************************************************************************

// The private state of the model.
static vector<double> state(Glottis *g)
{
  vector<double> v;
  if (GeometricGlottis *q = dynamic_cast<GeometricGlottis *>(g))
  {
    v.push_back(q->phase);
    v.push_back(q->time_s);
    v.push_back(q->supraglottalPressure_dPa);
  }
  else if (TwoMassModel *q = dynamic_cast<TwoMassModel *>(g))
  {
    v.push_back(q->pos);
    for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) v.push_back(q->relativeDisplacementBuffer[k][i]);
  }
  else if (TriangularGlottis *q = dynamic_cast<TriangularGlottis *>(g))
  {
    v.push_back(q->pos);
    for (int k = 0; k < 2; k++) for (int i = 0; i < 4; i++) v.push_back(q->relativeDisplacementBuffer[k][i]);
  }
  return v;
}

static IirFilter *filterOf(Glottis *g)
{
  if (GeometricGlottis *q = dynamic_cast<GeometricGlottis *>(g)) return &q->supraglottalPressureFilter;
  if (TwoMassModel *q = dynamic_cast<TwoMassModel *>(g)) return &q->supraglottalPressureFilter;
  if (TriangularGlottis *q = dynamic_cast<TriangularGlottis *>(g)) return &q->supraglottalPressureFilter;
  return NULL;
}

static void dumpParams(const char *kind, vector<Glottis::Parameter> &p)
{
  for (size_t i = 0; i < p.size(); i++)
  {
    R("p"); fprintf(out, " %s", kind); I(i);
    S(p[i].name); S(p[i].description); S(p[i].cgsUnit); D(p[i].factor); S(p[i].userUnit);
    D(p[i].min); D(p[i].max); D(p[i].neutral); D(p[i].x);
    E();
  }
}

static void dump(Glottis *g)
{
  R("dump"); S(g->getName()); I(g->getApertureParamIndex()); D(g->getAspirationStrength_dB());
  I(g->hasUnsavedChanges());
  I(g->staticParam.size()); I(g->controlParam.size()); I(g->derivedParam.size()); I(g->shape.size());
  E();
  dumpParams("static", g->staticParam);
  dumpParams("control", g->controlParam);
  dumpParams("derived", g->derivedParam);
  for (size_t k = 0; k < g->shape.size(); k++)
  {
    R("shape"); I(k); S(g->shape[k].name); I(g->shape[k].controlParam.size());
    for (double v : g->shape[k].controlParam) D(v);
    E();
  }
  R("saved"); I(g->savedState.staticParam.size());
  for (double v : g->savedState.staticParam) D(v);
  I(g->savedState.shape.size());
  E();
  for (size_t k = 0; k < g->savedState.shape.size(); k++)
  {
    R("savedshape"); I(k); S(g->savedState.shape[k].name); I(g->savedState.shape[k].controlParam.size());
    for (double v : g->savedState.shape[k].controlParam) D(v);
    E();
  }
  double l[2], a[2];
  g->getTubeData(l, a);
  R("tube"); D(l[0]); D(l[1]); D(a[0]); D(a[1]); E();
  R("state"); for (double v : state(g)) D(v); E();
  IirFilter *f = filterOf(g);
  R("filter"); I(f->order);
  for (int i = 0; i <= MAX_IIR_ORDER; i++) D(f->a[i]);
  for (int i = 0; i <= MAX_IIR_ORDER; i++) D(f->b[i]);
  I(f->pos);
  for (int i = 0; i < IIR_BUFFER_LENGTH; i++) D(f->inputBuffer[i]);
  for (int i = 0; i < IIR_BUFFER_LENGTH; i++) D(f->outputBuffer[i]);
  E();
}

static XmlNode *parse(const string &file, const string &tag)
{
  XmlNode *root = xmlParseFile(file, tag);
  if (root == NULL) { fprintf(stderr, "cannot parse %s\n", file.c_str()); exit(2); }
  return root;
}

// ****************************************************************************

struct Rng
{
  uint64_t s;
  uint64_t next()
  {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
};

static int run(In &in, const string &outdir)
{
  Glottis *g = NULL;
  double dt = 1.0 / (double)SAMPLING_RATE;
  bool initialShapesSet = false;
  double prev[Glottis::MAX_CONTROL_PARAMS] = { 0 };
  double target[Glottis::MAX_CONTROL_PARAMS] = { 0 };

  traceFile = fopen((outdir + "/trace.bin").c_str(), "wb");
  if (traceFile == NULL) { fprintf(stderr, "cannot write the trace\n"); exit(2); }

  while (in.more())
  {
    string op = in.s();
    if (op == "new")
    {
      g = GlottisFactory::makeGlottis((GlottisModel)in.n());
      R("new"); S(g->getName()); E();
    }
    else if (op == "byname")
    {
      string name = in.name();
      try { g = GlottisFactory::makeGlottis(name); R("byname"); S(g->getName()); E(); }
      catch (const std::invalid_argument &e) { R("exc"); S(e.what()); E(); }
    }
    else if (op == "speaker")
    {
      string file = in.s();
      int k = in.n();
      XmlNode *root = parse(file, "speaker");
      XmlNode *node = root->getChildElement("glottis_models")->childElement[k];
      g = GlottisFactory::makeGlottis(*node);
      R("speaker"); S(g->getName()); I(node->getAttributeInt("selected")); E();
    }
    else if (op == "node")
    {
      string file = in.s(), tag = in.s();
      int how = in.n();
      XmlNode *root = parse(file, tag);
      try
      {
        Glottis *h;
        if (how == 0) { h = GlottisFactory::makeGlottis(*root); }
        else if (how == 1) { string name = in.name(); h = GlottisFactory::makeGlottis(name, *root); }
        else { int t = in.n(); h = GlottisFactory::makeGlottis((GlottisModel)t, *root); }
        g = h;
        R("node"); S(g->getName()); E();
      }
      catch (const std::invalid_argument &e) { R("exc"); S(e.what()); E(); }
      // XmlAttributeNotFound::what() returns a dangling pointer: not printed.
      catch (const std::exception &e) { R("xmlexc"); E(); }
    }
    else if (op == "read")
    {
      string file = in.s(), tag = in.s();
      XmlNode *root = parse(file, tag);
      try { bool ok = g->readFromXml(*root); R("read"); I(ok); E(); }
      catch (const std::exception &e) { R("readexc"); E(); }
    }
    else if (op == "dump") { dump(g); }
    else if (op == "tube")
    {
      double l[2], a[2];
      g->getTubeData(l, a);
      R("tube"); D(l[0]); D(l[1]); D(a[0]); D(a[1]); E();
    }
    else if (op == "unsaved") { R("unsaved"); I(g->hasUnsavedChanges()); E(); }
    else if (op == "clear") { g->clearUnsavedChanges(); }
    else if (op == "calc") { g->calcGeometry(); }
    else if (op == "reset") { g->resetMotion(); }
    else if (op == "restrict") { g->restrictParams(g->controlParam); g->restrictParams(g->staticParam); }
    else if (op == "store") { g->storeControlParams(); }
    else if (op == "restore") { g->restoreControlParams(); }
    else if (op == "setcp") { int n = in.n(); for (int i = 0; i < n; i++) g->controlParam[i].x = in.d(); }
    else if (op == "setsp") { int n = in.n(); for (int i = 0; i < n; i++) g->staticParam[i].x = in.d(); }
    else if (op == "setrange")
    {
      int kind = in.n(), i = in.n();
      Glottis::Parameter &p = (kind == 0) ? g->staticParam[i] : g->controlParam[i];
      p.min = in.d(); p.max = in.d(); p.neutral = in.d();
    }
    else if (op == "editshape") { int k = in.n(), i = in.n(); g->shape[k].controlParam[i] = in.d(); }
    else if (op == "addshape")
    {
      Glottis::Shape s;
      s.name = in.name();
      int n = in.n();
      for (int i = 0; i < n; i++) s.controlParam.push_back(in.d());
      g->shape.push_back(s);
    }
    else if (op == "renameshape") { int k = in.n(); g->shape[k].name = in.name(); }
    else if (op == "delshape") { int k = in.n(); g->shape.erase(g->shape.begin() + k); }
    else if (op == "getshape")
    {
      string name = in.name();
      Glottis::Shape *s = g->getShape(name);
      R("getshape"); I(g->getShapeIndex(name)); I(s != NULL);
      if (s != NULL) { S(s->name); for (double v : s->controlParam) D(v); }
      E();
    }
    else if (op == "xml")
    {
      int indent = in.n(), selected = in.n();
      string file = in.s();
      ostringstream os;
      bool ok = g->writeToXml(os, indent, selected != 0);
      writeFile(outdir + "/" + file, os.str());
      R("xml"); I(ok); E();
    }
    else if (op == "xmlop")
    {
      string file = in.s();
      ostringstream os;
      os << *g;
      writeFile(outdir + "/" + file, os.str());
    }
    else if (op == "names")
    {
      string file = in.s();
      ostringstream os;
      g->printParamNames(os);
      writeFile(outdir + "/" + file, os.str());
    }
    else if (op == "values")
    {
      string file = in.s();
      double v[9];
      for (int i = 0; i < 9; i++) v[i] = in.d();
      ostringstream os;
      g->printParamValues(os, v[0], &v[1], v[5], v[6], v[7], v[8]);
      writeFile(outdir + "/" + file, os.str());
    }
    else if (op == "dt") { dt = in.d(); }
    else if (op == "synthreset") { g->resetMotion(); initialShapesSet = false; }
    else if (op == "target") { int n = in.n(); for (int i = 0; i < n; i++) target[i] = in.d(); }
    else if (op == "targetshape")
    {
      Glottis::Shape *s = g->getShape(in.name());
      if (s != NULL) { for (size_t i = 0; i < s->controlParam.size(); i++) target[i] = s->controlParam[i]; }
      R("targetshape"); I(s != NULL); E();
    }
    else if (op == "chunk")
    {
      int n = in.n(), mode = in.n();
      double pa[4] = { 0 }, pb[4] = { 0 }, s3 = 0.0;
      Rng rng = { 0 };
      if (mode == 0) { for (int j = 0; j < 4; j++) pa[j] = in.d(); }
      else if (mode == 1) { for (int j = 0; j < 4; j++) pa[j] = in.d(); for (int j = 0; j < 4; j++) pb[j] = in.d(); }
      else if (mode == 2) { rng.s = strtoull(in.s().c_str(), NULL, 10); for (int j = 0; j < 4; j++) { pa[j] = in.d(); pb[j] = in.d(); } }
      else { s3 = in.d(); }

      // Synthesizer::add, the part of the glottis.
      int numGlottisParams = (int)g->controlParam.size();
      if (initialShapesSet == false)
      {
        for (int i = 0; i < numGlottisParams; i++) prev[i] = target[i];
        initialShapesSet = true;
        continue;
      }
      if (n < 1) continue;

      double length_cm[2], area_cm2[2], p[4];
      for (int i = 0; i < n; i++)
      {
        double ratio = (double)i / (double)n;
        double ratio1 = 1.0 - ratio;
        for (int k = 0; k < numGlottisParams; k++)
        {
          g->controlParam[k].x = ratio1 * prev[k] + ratio * target[k];
        }
        g->calcGeometry();
        g->getTubeData(length_cm, area_cm2);
        double asp = g->getAspirationStrength_dB();

        if (mode == 0) { for (int j = 0; j < 4; j++) p[j] = pa[j]; }
        else if (mode == 1) { for (int j = 0; j < 4; j++) p[j] = pa[j] + (pb[j] - pa[j]) * ratio; }
        else if (mode == 2) { for (int j = 0; j < 4; j++) p[j] = pa[j] + (pb[j] - pa[j]) * rng.unit(); }
        else
        {
          // A Bernoulli pressure drop to the narrower section.
          double Ps = g->controlParam[Glottis::PRESSURE].x;
          double a1 = area_cm2[0], a2 = area_cm2[1];
          double a = (a1 < a2) ? a1 : a2;
          if (a < 0.0) a = 0.0;
          double b1 = (a1 > 1e-6) ? a1 : 1e-6;
          double b2 = (a2 > 1e-6) ? a2 : 1e-6;
          double r1 = a / b1, r2 = a / b2;
          p[0] = Ps;
          p[1] = Ps - Ps * r1 * r1;
          p[2] = Ps - Ps * r2 * r2;
          p[3] = s3 * Ps;
        }

        g->incTime(dt, p);

        for (int k = 0; k < numGlottisParams; k++) T(g->controlParam[k].x);
        for (size_t k = 0; k < g->derivedParam.size(); k++) T(g->derivedParam[k].x);
        T(length_cm[0]); T(length_cm[1]); T(area_cm2[0]); T(area_cm2[1]);
        T(asp);
        for (int j = 0; j < 4; j++) T(p[j]);
        for (double v : state(g)) T(v);
      }
      for (int i = 0; i < numGlottisParams; i++) prev[i] = target[i];
    }
    else if (op == "inc")
    {
      double p[4];
      for (int j = 0; j < 4; j++) p[j] = in.d();
      g->incTime(dt, p);
      R("inc"); for (double v : state(g)) D(v); E();
    }
    else if (op == "tension")
    {
      double f0 = in.d();
      double q = 0.0;
      if (TwoMassModel *m = dynamic_cast<TwoMassModel *>(g)) q = m->getTensionParameter(f0);
      else if (TriangularGlottis *m = dynamic_cast<TriangularGlottis *>(g)) q = m->getTensionParameter(f0);
      R("tension"); D(q); E();
    }
    else if (op == "lt")
    {
      double q = in.d(), length = 0.0, th[2] = { 0, 0 };
      if (TwoMassModel *m = dynamic_cast<TwoMassModel *>(g)) m->getLengthAndThickness(q, length, th);
      else if (TriangularGlottis *m = dynamic_cast<TriangularGlottis *>(g)) m->getLengthAndThickness(q, length, th);
      R("lt"); D(length); D(th[0]); D(th[1]); E();
    }
    else if (op == "ocd")
    {
      double ol[2], cl[2], ow[2], cz[2];
      dynamic_cast<TriangularGlottis *>(g)->getOpenCloseDimensions(ol, cl, ow, cz);
      R("ocd"); D(ol[0]); D(ol[1]); D(cl[0]); D(cl[1]); D(ow[0]); D(ow[1]); D(cz[0]); D(cz[1]); E();
    }
    else if (op == "contact")
    {
      double b[2], f[2];
      b[0] = in.d(); b[1] = in.d(); f[0] = in.d(); f[1] = in.d();
      double length = in.d(), thickness = in.d();
      R("contact"); D(dynamic_cast<TriangularGlottis *>(g)->getContactArea(b, f, length, thickness)); E();
    }
    else { fprintf(stderr, "glottis: unknown op %s\n", op.c_str()); exit(2); }
  }

  fclose(traceFile);
  return 0;
}

int main(int argc, char **argv)
{
  if (argc == 4 && string(argv[1]) == "run")
  {
    fflush(stdout);
    int keep = dup(1);
    dup2(2, 1);
    out = fdopen(keep, "w");
    In in(argv[2]);
    int result = run(in, argv[3]);
    fflush(stdout);
    fclose(out);
    return result;
  }
  fprintf(stderr, "usage: glottis run <script> <outdir>\n");
  return 2;
}
