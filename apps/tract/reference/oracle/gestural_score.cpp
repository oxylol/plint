// Oracle for the `gestural_score` part of the port: Sampa, SegmentSequence and GesturalScore.
//   gestural_score run <script> <outdir>
// The script is a list of operations (whitespace-separated tokens; numbers in a form strtod reads
// exactly; strings as "x" and their bytes in hex, "x" alone for the empty string). Each operation
// that reports prints one or more "R ..." lines (numbers with %.17g, strings in quotes). Curves,
// targets and tube sequences are written as raw doubles (little-endian) to <outdir>/trace.bin;
// files are written where the script says. The C++ code's own printing goes to stderr. An XML
// exception out of loadGesturesXml reports "loadexc".
//
// Operations on the models and the score:
//   speaker file              Speaker(file): the vocal tract and the glottis models
//   score k                   new GesturalScore(vocalTract, glottis[k]) (the old one deleted)
//   vel k pos neg | neutral k v | shapeparam name k v | shapename name new   change the vocal
//                             tract's data
//   dump | load file | save file | clear | testscore | calc | reset | curves | params t | f0stat
//   f0offset x | f0range x | f0slope x | pressure x | duration x | tau x | subst old new
//   put t start dur dval slope sval tau neutral | append t ... | insert t i ... | delete t i
//   limit t dur dval slope tau | initg t | index t pos | bounds t i
//   closing t name begin end connect | hasclosure t name gb ge tt | velic b e | hasvelic gb ge tt
//   create console | atof s | f0st x | f0hz x | pinv n m00 m01 ... | subspace p0..p18 | limitsub a b c d
//   ctxcons name at bt al bl | ctxvowel cname vname | constr t p0..p18 | tube n p0 p1 p2 p3
// Sampa and segment sequences:
//   sampa sym | seg file | segdump | segwrite file | segmin x | segesps file | segat t
//   segbounds i | segiter | segappend name dur | segset i key value | segtext i | segcheck i
//   seginsert i j | segdelete i | segparse line | segclear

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
#include <unistd.h>

#include "VocalTractLabBackend/Constants.h"
#include "VocalTractLabBackend/XmlNode.h"
#include "VocalTractLabBackend/Glottis.h"
#include "VocalTractLabBackend/VocalTract.h"
#include "VocalTractLabBackend/Speaker.h"
#include "VocalTractLabBackend/Sampa.h"
#include "VocalTractLabBackend/SegmentSequence.h"
#include "VocalTractLabBackend/GesturalScore.h"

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
  // A string: "x" and the bytes in hex.
  string str()
  {
    string t = s();
    if (t.empty() || t[0] != 'x') { fprintf(stderr, "bad string token %s\n", t.c_str()); exit(2); }
    string r;
    for (size_t k = 1; k + 1 < t.size(); k += 2) { r += (char)strtol(t.substr(k, 2).c_str(), NULL, 16); }
    return r;
  }
  double d() { string t = s(); return strtod(t.c_str(), NULL); }
  int n() { string t = s(); return (int)strtol(t.c_str(), NULL, 10); }
};

static FILE *out = NULL;
static void R(const char *op) { fprintf(out, "R %s", op); }
static void D(double x) { fprintf(out, " %.17g", x); }
static void I(long long k) { fprintf(out, " %lld", k); }
static void S(const string &s) { fprintf(out, " \"%s\"", s.c_str()); }
static void E() { fprintf(out, "\n"); }

static FILE *traceFile = NULL;
static void T(double x) { fwrite(&x, sizeof(double), 1, traceFile); }

// ****************************************************************************

static VocalTract *vt = NULL;
static vector<Glottis *> glottis;
static GesturalScore *gs = NULL;
static SegmentSequence seq;

static Gesture readGesture(In &in)
{
  Gesture g;
  g.duration_s = in.d();
  g.dVal = in.d();
  g.slope = in.d();
  g.sVal = in.str();
  g.tau_s = in.d();
  g.neutral = in.n() != 0;
  return g;
}

static void dumpGesture(int t, int i, const Gesture &g)
{
  R("g"); I(t); I(i); D(g.duration_s); D(g.dVal); D(g.slope); S(g.sVal); D(g.tau_s); I(g.neutral); E();
}

static void dumpScore()
{
  for (int t = 0; t < GesturalScore::NUM_GESTURE_TYPES; t++)
  {
    GestureSequence &s = gs->gestures[t];
    R("seq"); I(t); S(s.name); S(s.abbr); S(s.unit); D(s.minValue); D(s.maxValue); D(s.minSlope); D(s.maxSlope);
    D(s.minTau_s); D(s.maxTau_s); I(s.nominalValues); I(s.numGestures()); D(s.getDuration_s()); E();
    for (int i = 0; i < s.numGestures(); i++) { dumpGesture(t, i, *s.getGesture(i)); }
  }
  R("score"); D(gs->getScoreDuration_s()); I(gs->getDuration_pt()); I(gs->getPos_pt()); E();
}

static int numGlottisParams() { return (int)gs->glottis->controlParam.size(); }

static void traceTargets(vector<Target> &v)
{
  T((double)v.size());
  for (Target &t : v) { T(t.duration); T(t.value); T(t.slope); T(t.tau_s); }
}

static void traceCurves()
{
  int ng = numGlottisParams();
  for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { traceTargets(gs->tractParamTargets[i]); }
  for (int i = 0; i < ng; i++) { traceTargets(gs->glottisParamTargets[i]); }
  for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { for (double x : gs->tractParamCurve[i]) { T(x); } }
  for (int i = 0; i < ng; i++) { for (double x : gs->glottisParamCurve[i]) { T(x); } }
}

static void dumpSegment(int i, Segment *s)
{
  R("s"); I(i); D(s->duration_s); E();
  for (int k = 0; k < Segment::MAX_LABELS; k++)
  {
    if (!s->key[k].empty() || !s->value[k].empty()) { R("kv"); I(i); I(k); S(s->key[k]); S(s->value[k]); E(); }
  }
}

static void readParams(In &in, double *p)
{
  for (int k = 0; k < VocalTract::NUM_PARAMS; k++) { p[k] = in.d(); }
}

static int run(In &in, const string &dir)
{
  traceFile = fopen((dir + "/trace.bin").c_str(), "wb");
  if (traceFile == NULL) { fprintf(stderr, "cannot write the trace\n"); return 2; }

  while (in.more())
  {
    string op = in.s();

    if (op == "speaker")
    {
      string file = in.s();
      Speaker sp(file);
      vt = sp.getVocalTract();
      glottis = sp.getGlottisModels();
      R("speaker"); I(glottis.size()); I(sp.getSelectedGlottis()); I(vt->shapes.size()); E();
    }
    else if (op == "score")
    {
      int k = in.n();
      delete gs;
      gs = new GesturalScore(vt, glottis[k]);
      R("score"); S(glottis[k]->getName()); E();
    }
    else if (op == "vel")
    {
      int k = in.n();
      vt->anatomy.positiveVelocityFactor[k] = in.d();
      vt->anatomy.negativeVelocityFactor[k] = in.d();
    }
    else if (op == "neutral")
    {
      int k = in.n();
      vt->param[k].neutral = in.d();
    }
    else if (op == "shapeparam")
    {
      string name = in.str();
      int k = in.n();
      double v = in.d();
      vt->shapes[vt->getShapeIndex(name)].param[k] = v;
    }
    else if (op == "shapename")
    {
      string name = in.str();
      string newName = in.str();
      vt->shapes[vt->getShapeIndex(name)].name = newName;
    }
    else if (op == "dump") { dumpScore(); }
    else if (op == "load")
    {
      string file = in.s();
      bool inRange = false;
      try
      {
        bool ok = gs->loadGesturesXml(file, inRange);
        R("load"); I(ok); I(inRange); E();
      }
      catch (const std::exception &e)
      {
        R("loadexc"); E();
      }
    }
    else if (op == "save") { string file = in.s(); R("save"); I(gs->saveGesturesXml(file)); E(); }
    else if (op == "clear") { gs->clear(); }
    else if (op == "testscore") { gs->initTestScore(); }
    else if (op == "calc") { gs->calcCurves(); }
    else if (op == "reset") { gs->resetSequence(); }
    else if (op == "curves") { traceCurves(); }
    else if (op == "params")
    {
      double t = in.d();
      double tp[VocalTract::NUM_PARAMS], gp[Glottis::MAX_CONTROL_PARAMS];
      gs->getParams(t, tp, gp);
      R("params");
      for (int k = 0; k < VocalTract::NUM_PARAMS; k++) { D(tp[k]); }
      for (int k = 0; k < numGlottisParams(); k++) { D(gp[k]); }
      E();
    }
    else if (op == "f0stat")
    {
      double a, b, c, d;
      gs->getF0Statistic(a, b, c, d);
      R("f0stat"); D(a); D(b); D(c); D(d); E();
    }
    else if (op == "f0offset") { gs->changeF0Offset(in.d()); }
    else if (op == "f0range") { gs->changeF0Range(in.d()); }
    else if (op == "f0slope") { gs->changeF0TargetSlope(in.d()); }
    else if (op == "pressure") { gs->changeSubglottalPressure(in.d()); }
    else if (op == "duration") { gs->changeDuration(in.d()); }
    else if (op == "tau") { gs->changeTimeConstants(in.d()); }
    else if (op == "subst") { string a = in.str(); string b = in.str(); gs->substituteGlottalShapes(a, b); }
    else if (op == "put")
    {
      int t = in.n();
      double start = in.d();
      Gesture g = readGesture(in);
      gs->gestures[t].putGesture(g, start);
      R("put"); D(g.duration_s); E();
    }
    else if (op == "append") { int t = in.n(); Gesture g = readGesture(in); gs->gestures[t].appendGesture(g); }
    else if (op == "insert") { int t = in.n(); int i = in.n(); Gesture g = readGesture(in); gs->gestures[t].insertGesture(g, i); }
    else if (op == "delete") { int t = in.n(); gs->gestures[t].deleteGesture(in.n()); }
    else if (op == "limit")
    {
      int t = in.n();
      Gesture g;
      g.duration_s = in.d(); g.dVal = in.d(); g.slope = in.d(); g.tau_s = in.d();
      gs->gestures[t].limitGestureParams(g);
      R("limit"); D(g.duration_s); D(g.dVal); D(g.slope); D(g.tau_s); E();
    }
    else if (op == "initg")
    {
      int t = in.n();
      Gesture g;
      g.sVal = "something";
      gs->gestures[t].initGestureParams(g);
      R("initg"); D(g.duration_s); D(g.dVal); D(g.slope); S(g.sVal); D(g.tau_s); I(g.neutral); E();
    }
    else if (op == "index") { int t = in.n(); double p = in.d(); R("index"); I(gs->gestures[t].getIndexAt(p)); E(); }
    else if (op == "bounds")
    {
      int t = in.n(), i = in.n();
      GestureSequence &s = gs->gestures[t];
      R("bounds"); D(s.getGestureBegin_s(i)); D(s.getGestureEnd_s(i)); I(s.isValidIndex(i)); I(s.getGesture(i) != NULL); E();
    }
    else if (op == "closing")
    {
      int t = in.n();
      string name = in.str();
      double b = in.d(), e = in.d();
      int connect = in.n();
      gs->addClosingGesture((GesturalScore::GestureType)t, name, b, e, connect != 0);
    }
    else if (op == "hasclosure")
    {
      int t = in.n();
      string name = in.str();
      double gb = in.d(), ge = in.d(), tt = in.d();
      R("hasclosure"); I(gs->hasVocalTactClosure((GesturalScore::GestureType)t, name, gb, ge, tt)); E();
    }
    else if (op == "velic") { double b = in.d(), e = in.d(); gs->addVelicOpeningGesture(b, e); }
    else if (op == "hasvelic")
    {
      double gb = in.d(), ge = in.d(), tt = in.d();
      R("hasvelic"); I(gs->hasVelicOpening(gb, ge, tt)); E();
    }
    else if (op == "create") { gs->createFromSegmentSequence(&seq, in.n() != 0); }
    else if (op == "atof") { string s = in.str(); R("atof"); D(atof(s.c_str())); E(); }
    else if (op == "f0st") { R("f0st"); D(GesturalScore::getF0_st(in.d())); E(); }
    else if (op == "f0hz") { R("f0hz"); D(GesturalScore::getF0_Hz(in.d())); E(); }
    else if (op == "pinv")
    {
      int n = in.n();
      vector<double> m(2 * n), inv(2 * n);
      for (int k = 0; k < 2 * n; k++) { m[k] = in.d(); }
      GesturalScore::getPseudoInverseNx2((double (*)[2])m.data(), n, inv.data());
      R("pinv"); for (double x : inv) { D(x); } E();
    }
    else if (op == "subspace")
    {
      double p[VocalTract::NUM_PARAMS];
      readParams(in, p);
      double a, b, c, d;
      GesturalScore::mapToVowelSubspace(vt, p, a, b, c, d);
      R("subspace"); D(a); D(b); D(c); D(d);
      GesturalScore::limitVowelSubspaceCoord(a, b, c, d);
      D(a); D(b); D(c); D(d); E();
    }
    else if (op == "limitsub")
    {
      double a = in.d(), b = in.d(), c = in.d(), d = in.d();
      GesturalScore::limitVowelSubspaceCoord(a, b, c, d);
      R("limitsub"); D(a); D(b); D(c); D(d); E();
    }
    else if (op == "ctxcons")
    {
      string name = in.str();
      double at = in.d(), bt = in.d(), al = in.d(), bl = in.d();
      double p[VocalTract::NUM_PARAMS];
      bool ok = GesturalScore::getContextDependentConsonant(vt, name.c_str(), at, bt, al, bl, p);
      R("ctxcons"); I(ok); for (double x : p) { D(x); } E();
    }
    else if (op == "ctxvowel")
    {
      string c = in.str(), v = in.str();
      double p[VocalTract::NUM_PARAMS];
      bool ok = GesturalScore::getContextDependentConsonant(vt, c.c_str(), v.c_str(), p);
      R("ctxvowel"); I(ok); for (double x : p) { D(x); } E();
    }
    else if (op == "constr")
    {
      int t = in.n();
      double p[VocalTract::NUM_PARAMS];
      readParams(in, p);
      double a = GesturalScore::getConstrictionArea_cm2(vt, p, (GesturalScore::GestureType)t);
      R("constr"); D(a); for (int k = 0; k < VocalTract::NUM_PARAMS; k++) { D(vt->param[k].x); } E();
    }
    else if (op == "tube")
    {
      int n = in.n();
      double p[4];
      for (int k = 0; k < 4; k++) { p[k] = in.d(); }
      Tube tube;
      for (int s = 0; s < n; s++)
      {
        gs->getTube(tube);
        for (int i = 0; i < Tube::NUM_PHARYNX_MOUTH_SECTIONS; i++)
        {
          Tube::Section &ts = tube.pharynxMouthSection[i];
          T(ts.area_cm2); T(ts.length_cm); T(ts.pos_cm); T(ts.volume_cm3); T((double)ts.articulator);
        }
        for (int i = 0; i < Tube::NUM_GLOTTIS_SECTIONS; i++)
        {
          T(tube.glottisSection[i].area_cm2); T(tube.glottisSection[i].length_cm);
        }
        T(tube.aspirationStrength_dB); T(tube.teethPosition_cm); T(tube.tongueTipSideElevation);
        double pressure, flow;
        int section;
        gs->getPressureSource(pressure, section);
        T(pressure); T(section);
        gs->getFlowSource(flow, section);
        T(flow); T(section);
        for (int k = 0; k < numGlottisParams(); k++) { T(gs->glottis->controlParam[k].x); }
        T(gs->getPos_pt());
        gs->incPos(p);
      }
    }
    else if (op == "sampa")
    {
      string s = in.str();
      R("sampa"); S(s); I(Sampa::getIndex(s)); I(Sampa::isPhoneme(s)); I(Sampa::isVowel(s)); I(Sampa::isDiphthong(s));
      I(Sampa::isConsonant(s)); I(Sampa::isFricative(s)); I(Sampa::isPlosive(s)); I(Sampa::isNasal(s));
      I(Sampa::isLateral(s)); I(Sampa::isAlveolar(s)); I(Sampa::isVoiced(s)); E();
    }
    else if (op == "seg") { string file = in.s(); R("seg"); I(seq.readFromFile(file)); E(); }
    else if (op == "segclear") { seq.clear(); }
    else if (op == "segdump")
    {
      R("segs"); I(seq.numSegments()); D(seq.getDuration_s()); E();
      for (int i = 0; i < seq.numSegments(); i++) { dumpSegment(i, seq.getSegment(i)); }
    }
    else if (op == "segwrite") { string file = in.s(); R("segwrite"); I(seq.writeToFile(file)); E(); }
    else if (op == "segmin") { seq.setMinSegmentDuration(in.d()); }
    else if (op == "segesps") { string file = in.s(); R("segesps"); I(seq.importFromEsps(file)); E(); }
    else if (op == "segat") { double t = in.d(); R("segat"); I(seq.getIndexAt(t)); E(); }
    else if (op == "segbounds")
    {
      int i = in.n();
      R("segbounds"); D(seq.getSegmentBegin_s(i)); D(seq.getSegmentEnd_s(i)); I(seq.isValidIndex(i)); E();
    }
    else if (op == "segiter")
    {
      double a, b;
      Segment *s;
      Segment *first = seq.getSegment(0);
      seq.resetIteration();
      while ((s = seq.getNextPhone(a, b)) != NULL) { R("phone"); I(s - first); D(a); D(b); E(); }
      R("phone"); I(-1); D(a); D(b); E();
      const char *names[3] = { "syllable", "word", "phrase" };
      for (int k = 0; k < 3; k++)
      {
        seq.resetIteration();
        while (true)
        {
          if (k == 0) { s = seq.getNextSyllable(a, b); }
          else if (k == 1) { s = seq.getNextWord(a, b); }
          else { s = seq.getNextPhrase(a, b); }
          R(names[k]); I(s == NULL ? -1 : s - first); D(a); D(b); E();
          if (s == NULL) { break; }
        }
      }
    }
    else if (op == "segappend") { string name = in.str(); double d = in.d(); seq.appendSegment(name, d); }
    else if (op == "segset")
    {
      int i = in.n();
      string k = in.str(), v = in.str();
      R("segset"); I(seq.getSegment(i)->setValue(k, v)); E();
    }
    else if (op == "segtext") { int i = in.n(); R("segtext"); S(seq.getSegment(i)->getTextLine()); E(); }
    else if (op == "segcheck") { int i = in.n(); R("segcheck"); S(seq.getSegment(i)->check()); E(); }
    else if (op == "segvalue") { int i = in.n(); string k = in.str(); R("segvalue"); S(seq.getSegment(i)->getValue(k)); E(); }
    else if (op == "seginsert") { int i = in.n(), j = in.n(); Segment s = *seq.getSegment(j); seq.insertSegment(s, i); }
    else if (op == "segdelete") { seq.deleteSegment(in.n()); }
    else if (op == "segparse")
    {
      string line = in.str();
      Segment s;
      bool ok = s.parse(line);
      R("segparse"); I(ok); E();
      dumpSegment(-1, &s);
    }
    else { fprintf(stderr, "gestural_score: unknown op %s\n", op.c_str()); exit(2); }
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
  fprintf(stderr, "usage: gestural_score run <script> <outdir>\n");
  return 2;
}
