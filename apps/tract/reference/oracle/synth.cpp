// Oracle for the `synth` part of the port: Speaker, Synthesizer and the VocalTractLab API. Numbers
// go to the output file as raw IEEE doubles (an exact round trip); a string is its length and then
// its bytes, each as a double. crates/vtl/tests/synth.rs builds the same stream from the Rust port.
//
//   synth speaker <in.speaker> <out.xml>             Speaker(file), then Speaker::save(out.xml)
//   synth api <script> <out.bin>                     the API calls of the script, one process (below)
//   synth track <speaker> <ges> <out.bin>            a GesturalScore of the speaker's models: its
//       duration, the number of glottis parameters, then getParams() at i*110/44100 s for
//       i = 0 .. duration/110 + 1 (the positions synthesizeGesturalScore and
//       gesturalScoreToTractSequenceFile ask for)
//   synth tubeseq <speaker> <ges> <out.txt>          gesturalScoreToTubeSequenceFile
//   synth tubeaudio <speaker> <file> <out.bin>       synthesizeTubeSequence: ok, then the audio
//   synth static <speaker> <shape> <short> <constF0> <out.bin>
//                                                    synthesizeStaticPhoneme for a vocal tract shape
//   synth copy <in.bin> <start> <length> <out.bin>   copySignal of the doubles into a Signal16
//   synth time <speaker> <ges> <reps>                ms per vtlGesturalScoreToAudio (to stdout)
//
// The script of `api` is whitespace-separated tokens; every command writes its return value first
// and then (on success) what the call returns:
//   init <speaker> | close | save <file> | autoroot <0|1> | constants | tractinfo | glottisinfo
//   staticinfo | tractparams <shape> | glottisparams <shape>
//   tube <19> | fasttube <19> | fulltube <19> | limited <19>
//   tf <n> <opts> <19> | tli <n> <opts> <freq> <19>       opts: "d" (NULL) or 11 numbers
//       (spectrumType radiationType boundaryLayer heatConduction softWalls hagenResistance
//       innerLengthCorrections lumpedElements paranasalSinuses piriformFossa staticPressureDrops)
//   crosssections <19> | profiles <k> <19> | centerline <19> | outlines <19> | ribs <19>
//   widths <19> | vertices <surface> <19> | cuts <k> <19>
//   reset | addtract <n> <19> <ng> | addtube <n> <40 lengths> <40 areas> <40 articulators>
//       <incisor> <velum> <ttse> <ng> | block <frames> <step> <frames*19> <frames*ng>
//   apitest <speaker> | tractseq <file> <wav|-> | ges2tract <ges> <seq> | seg2ges <seg> <ges>
//   gesdur <ges> | ges2audio <ges> <wav|->
//   gcalc <ng> | ginc <dt> <4 pressures> <ng> | greset
//   tdsopt <7 bools> | tdsreset | fossa <length> <volume>
//   tdsrun <40 lengths> <40 areas> <40 articulators> <incisor> <velum> <ttse> <filtering>
//       <section> <amp>
// <ng> is the number of glottis parameters of the selected model (vtlGetConstants).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#define private public
#define protected public
#include "VocalTractLabBackend/Speaker.h"
#include "VocalTractLabBackend/Synthesizer.h"
#include "VocalTractLabBackend/GesturalScore.h"
#include "VocalTractLabBackend/TdsModel.h"
#include "VocalTractLabBackend/Signal.h"
#undef private
#undef protected
#include "VocalTractLabApi.h"

using namespace std;

static vector<double> outv;

static void put(double v) { outv.push_back(v); }

static void puts_(const char *s)
{
  size_t n = strlen(s);
  put((double)n);
  for (size_t i = 0; i < n; i++) { put((double)(unsigned char)s[i]); }
}

static void writeOut(const char *path)
{
  FILE *f = fopen(path, "wb");
  if (!f) { fprintf(stderr, "synth: cannot write %s\n", path); exit(2); }
  if (!outv.empty()) { fwrite(outv.data(), sizeof(double), outv.size(), f); }
  fclose(f);
}

struct Script
{
  vector<string> tok;
  size_t i = 0;
  Script(const char *path)
  {
    ifstream f(path);
    if (!f) { fprintf(stderr, "synth: cannot read %s\n", path); exit(2); }
    string t;
    while (f >> t) { tok.push_back(t); }
  }
  bool more() const { return i < tok.size(); }
  string s()
  {
    if (i >= tok.size()) { fprintf(stderr, "synth: script ends early\n"); exit(2); }
    return tok[i++];
  }
  double d() { return strtod(s().c_str(), NULL); }
  int n() { return (int)d(); }
  void ds(double *x, int k) { for (int j = 0; j < k; j++) { x[j] = d(); } }
};

static int numGlottis()
{
  int a, b, c, ng, e;
  double f;
  vtlGetConstants(&a, &b, &c, &ng, &e, &f);
  return ng;
}

static bool readOpts(Script &sc, TransferFunctionOptions &o)
{
  string first = sc.s();
  if (first == "d") { return false; }
  o.spectrumType = (SpectrumType)(int)strtod(first.c_str(), NULL);
  o.radiationType = (RadiationType)sc.n();
  o.boundaryLayer = sc.n() != 0;
  o.heatConduction = sc.n() != 0;
  o.softWalls = sc.n() != 0;
  o.hagenResistance = sc.n() != 0;
  o.innerLengthCorrections = sc.n() != 0;
  o.lumpedElements = sc.n() != 0;
  o.paranasalSinuses = sc.n() != 0;
  o.piriformFossa = sc.n() != 0;
  o.staticPressureDrops = sc.n() != 0;
  return true;
}

static void putAll(const double *x, int n) { for (int j = 0; j < n; j++) { put(x[j]); } }
static void putAll(const int *x, int n) { for (int j = 0; j < n; j++) { put((double)x[j]); } }

static void cmdApi(const char *scriptPath, const char *outPath)
{
  Script sc(scriptPath);
  const int NP = VocalTract::NUM_PARAMS;
  const int NT = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
  const int NS = Tube::NUM_SECTIONS;
  static char b1[65536], b2[65536], b3[65536];

  while (sc.more())
  {
    string c = sc.s();
    double tp[64];
    double gp[64];

    if (c == "init") { put(vtlInitialize(sc.s().c_str())); }
    else if (c == "close") { put(vtlClose()); }
    else if (c == "save") { put(vtlSaveSpeaker(sc.s().c_str())); }
    else if (c == "autoroot") { put(vtlCalcTongueRootAutomatically(sc.n() != 0)); }
    else if (c == "constants")
    {
      int a, b, cc, d, e;
      double f;
      put(vtlGetConstants(&a, &b, &cc, &d, &e, &f));
      put(a); put(b); put(cc); put(d); put(e); put(f);
    }
    else if (c == "tractinfo" || c == "glottisinfo")
    {
      double mn[64], mx[64], st[64];
      int rc = (c == "tractinfo") ? vtlGetTractParamInfo(b1, b2, b3, mn, mx, st)
                                  : vtlGetGlottisParamInfo(b1, b2, b3, mn, mx, st);
      int n = (c == "tractinfo") ? NP : numGlottis();
      put(rc);
      puts_(b1); puts_(b2); puts_(b3);
      putAll(mn, n); putAll(mx, n); putAll(st, n);
    }
    else if (c == "staticinfo")
    {
      double mn[64], mx[64], st[64];
      int num = 0;
      put(vtlGetGlottisStaticParamInfo(b1, mn, mx, st, &num));
      put(num);
      puts_(b1);
      putAll(mn, num); putAll(mx, num); putAll(st, num);
    }
    else if (c == "tractparams")
    {
      int rc = vtlGetTractParams(sc.s().c_str(), tp);
      put(rc);
      if (rc == 0) { putAll(tp, NP); }
    }
    else if (c == "glottisparams")
    {
      int rc = vtlGetGlottisParams(sc.s().c_str(), gp);
      put(rc);
      if (rc == 0) { putAll(gp, numGlottis()); }
    }
    else if (c == "tube" || c == "fasttube")
    {
      sc.ds(tp, NP);
      double len[NT], area[NT], inc, ttse, vel;
      int art[NT];
      int rc = (c == "tube") ? vtlTractToTube(tp, len, area, art, &inc, &ttse, &vel)
                             : vtlFastTractToTube(tp, len, area, art, &inc, &ttse, &vel);
      put(rc);
      putAll(len, NT); putAll(area, NT); putAll(art, NT);
      put(inc); put(ttse); put(vel);
    }
    else if (c == "fulltube")
    {
      sc.ds(tp, NP);
      double len[NS], area[NS], vol[NS], wm[NS], ws[NS], wr[NS], inc, ttse, vel, fl, fv;
      int art[NS];
      put(vtlTractToFullTube(tp, len, area, vol, wm, ws, wr, art, &inc, &ttse, &vel, &fl, &fv));
      putAll(len, NS); putAll(area, NS); putAll(vol, NS); putAll(wm, NS); putAll(ws, NS); putAll(wr, NS);
      putAll(art, NS);
      put(inc); put(ttse); put(vel); put(fl); put(fv);
    }
    else if (c == "limited")
    {
      sc.ds(tp, NP);
      double out[NP];
      put(vtlInputTractToLimitedTract(tp, out));
      putAll(out, NP);
    }
    else if (c == "tf")
    {
      int n = sc.n();
      TransferFunctionOptions o;
      bool given = readOpts(sc, o);
      sc.ds(tp, NP);
      int m = n < 16 ? 16 : n;
      vector<double> mag(m), ph(m);
      put(vtlGetTransferFunction(tp, n, given ? &o : NULL, mag.data(), ph.data()));
      putAll(mag.data(), m); putAll(ph.data(), m);
    }
    else if (c == "tli")
    {
      int n = sc.n();
      TransferFunctionOptions o;
      bool given = readOpts(sc, o);
      int freq = sc.n();
      sc.ds(tp, NP);
      double v[8][NS];
      double z[6];
      int rc = vtlGetTLIntermediateValues(tp, n, given ? &o : NULL, freq, v[0], v[1], v[2], v[3], v[4], v[5], v[6],
        v[7], &z[0], &z[1], &z[2], &z[3], &z[4], &z[5]);
      put(rc);
      if (rc == 0)
      {
        for (int k = 0; k < 8; k++) { putAll(v[k], NS); }
        putAll(z, 6);
      }
    }
    else if (c == "crosssections")
    {
      sc.ds(tp, NP);
      const int N = VocalTract::NUM_CENTERLINE_POINTS;
      double a[N], p[N];
      int art[N];
      put(vtlGetCrossSections(tp, a, p, art));
      putAll(a, N); putAll(p, N); putAll(art, N);
    }
    else if (c == "profiles")
    {
      int k = sc.n();
      sc.ds(tp, NP);
      double up[VocalTract::NUM_PROFILE_SAMPLES], lo[VocalTract::NUM_PROFILE_SAMPLES], info[6];
      int rc = vtlGetProfiles(tp, k, up, lo, info);
      put(rc);
      if (rc == 0)
      {
        putAll(up, VocalTract::NUM_PROFILE_SAMPLES); putAll(lo, VocalTract::NUM_PROFILE_SAMPLES); putAll(info, 6);
      }
    }
    else if (c == "centerline")
    {
      sc.ds(tp, NP);
      double d[VocalTract::NUM_CENTERLINE_POINTS * 5];
      put(vtlGetCenterline(tp, d));
      putAll(d, VocalTract::NUM_CENTERLINE_POINTS * 5);
    }
    else if (c == "outlines")
    {
      sc.ds(tp, NP);
      static double d[1 << 20];
      int sizes[4];
      put(vtlGetOutlines(tp, d, sizes));
      putAll(sizes, 4);
      putAll(d, 2 * (sizes[0] + sizes[1] + sizes[2] + sizes[3]));
    }
    else if (c == "ribs" || c == "widths")
    {
      sc.ds(tp, NP);
      double d[VocalTract::MAX_TONGUE_RIBS_GLOBAL * 6];
      int n = 0;
      put(c == "ribs" ? vtlGetTongueRibData(tp, d, &n) : vtlGetTongueWidthBounds(tp, d, &n));
      put(n);
      putAll(d, n * (c == "ribs" ? 6 : 2));
    }
    else if (c == "vertices")
    {
      int s = sc.n();
      sc.ds(tp, NP);
      static double d[1 << 20];
      int nr = 0, np = 0;
      int rc = vtlGetSurfaceVertices(tp, s, d, &nr, &np);
      put(rc);
      if (rc == 0) { put(nr); put(np); putAll(d, nr * np * 3); }
    }
    else if (c == "cuts")
    {
      int k = sc.n();
      sc.ds(tp, NP);
      static double d[2048 * 8];
      int n = 0;
      int rc = vtlGetCuts(tp, k, d, &n);
      put(rc);
      if (rc == 0) { put(n); putAll(d, n * 8); }
    }
    else if (c == "reset") { put(vtlSynthesisReset()); }
    else if (c == "addtract")
    {
      int n = sc.n();
      sc.ds(tp, NP);
      sc.ds(gp, numGlottis());
      vector<double> a(n > 0 ? n : 1);
      int rc = vtlSynthesisAddTract(n, a.data(), tp, gp);
      put(rc);
      if (rc == 0) { putAll(a.data(), n); }
    }
    else if (c == "addtube")
    {
      int n = sc.n();
      double len[NT], area[NT], art[NT];
      int arti[NT];
      sc.ds(len, NT); sc.ds(area, NT); sc.ds(art, NT);
      for (int k = 0; k < NT; k++) { arti[k] = (int)art[k]; }
      double inc = sc.d(), vel = sc.d(), ttse = sc.d();
      sc.ds(gp, numGlottis());
      vector<double> a(n > 0 ? n : 1);
      int rc = vtlSynthesisAddTube(n, a.data(), len, area, arti, inc, vel, ttse, gp);
      put(rc);
      if (rc == 0) { putAll(a.data(), n); }
    }
    else if (c == "block")
    {
      int frames = sc.n(), step = sc.n();
      int ng = numGlottis();
      vector<double> t(frames * NP), g(frames * ng);
      sc.ds(t.data(), frames * NP);
      sc.ds(g.data(), frames * ng);
      int len = (frames - 1) * step;
      vector<double> a(len > 0 ? len : 1);
      put(vtlSynthBlock(t.data(), g.data(), frames, step, a.data(), true));
      putAll(a.data(), len > 0 ? len : 0);
    }
    else if (c == "apitest")
    {
      vector<double> a(44100);
      int n = 0;
      put(vtlApiTest(sc.s().c_str(), a.data(), &n));
      put(n);
      putAll(a.data(), n);
    }
    else if (c == "tractseq" || c == "ges2audio")
    {
      string file = sc.s(), wav = sc.s();
      if (wav == "-") { wav = ""; }
      static vector<double> a(44100 * 600);
      int n = 0;
      int rc = (c == "tractseq") ? vtlTractSequenceToAudio(file.c_str(), wav.c_str(), a.data(), &n)
                                 : vtlGesturalScoreToAudio(file.c_str(), wav.c_str(), a.data(), &n, true);
      put(rc);
      // With an error (the WAV file could not be saved) the C++ still returns the audio; the
      // Rust API returns the error only.
      if (rc != 0) { n = 0; }
      put(n);
      putAll(a.data(), n);
    }
    else if (c == "ges2tract")
    {
      string ges = sc.s(), seq = sc.s();
      put(vtlGesturalScoreToTractSequence(ges.c_str(), seq.c_str()));
    }
    else if (c == "seg2ges")
    {
      string seg = sc.s(), ges = sc.s();
      put(vtlSegmentSequenceToGesturalScore(seg.c_str(), ges.c_str(), true));
    }
    else if (c == "gesdur")
    {
      int na = -1, ng = -1;
      put(vtlGetGesturalScoreDuration(sc.s().c_str(), &na, &ng));
      put(na); put(ng);
    }
    else if (c == "gcalc" || c == "ginc")
    {
      double dt = 0.0, p[4] = { 0, 0, 0, 0 };
      if (c == "ginc") { dt = sc.d(); sc.ds(p, 4); }
      sc.ds(gp, numGlottis());
      double der[64], len[2], area[2];
      int nd = 0;
      int rc = (c == "gcalc") ? vtlGlottisCalcGeometry(gp, der, &nd, len, area)
                              : vtlGlottisIncTime(dt, p, gp, der, &nd, len, area);
      put(rc); put(nd);
      putAll(der, nd); putAll(len, 2); putAll(area, 2);
    }
    else if (c == "greset") { put(vtlGlottisResetMotion()); }
    else if (c == "tdsopt")
    {
      bool o[7];
      for (int k = 0; k < 7; k++) { o[k] = sc.n() != 0; }
      put(vtlTdsSetOptions(o[0], o[1], o[2], o[3], o[4], o[5], o[6]));
    }
    else if (c == "tdsreset") { put(vtlTdsResetMotion()); }
    else if (c == "fossa")
    {
      double l = sc.d(), v = sc.d();
      put(vtlSetFossaDims(l, v));
    }
    else if (c == "tdsrun")
    {
      double len[NT], area[NT], art[NT];
      int arti[NT];
      sc.ds(len, NT); sc.ds(area, NT); sc.ds(art, NT);
      for (int k = 0; k < NT; k++) { arti[k] = (int)art[k]; }
      double inc = sc.d(), vel = sc.d(), ttse = sc.d();
      bool filtering = sc.n() != 0;
      int section = sc.n();
      double amp = sc.d();
      double v[11][NS];
      double bc[TdsModel::NUM_BRANCH_CURRENTS];
      double mouth, nostril, skin;
      put(vtlTdsSetTubeAndRun(len, area, arti, inc, vel, ttse, filtering, section, amp, v[0], v[1], v[2], v[3],
        v[4], v[5], v[6], v[7], v[8], v[9], v[10], bc, &mouth, &nostril, &skin));
      for (int k = 0; k < 11; k++) { putAll(v[k], NS); }
      putAll(bc, TdsModel::NUM_BRANCH_CURRENTS);
      put(mouth); put(nostril); put(skin);
    }
    else
    {
      fprintf(stderr, "synth: unknown command %s\n", c.c_str());
      exit(2);
    }
  }
  writeOut(outPath);
}

// ****************************************************************************

static Glottis *selected(Speaker &sp) { return sp.getGlottisModels()[sp.getSelectedGlottis()]; }

static void cmdTrack(const char *speaker, const char *ges, const char *outPath)
{
  Speaker sp(speaker);
  Glottis *g = selected(sp);
  GesturalScore gs(sp.getVocalTract(), g);
  bool inRange = true;
  if (!gs.loadGesturesXml(string(ges), inRange)) { fprintf(stderr, "synth: cannot load %s\n", ges); exit(2); }
  gs.calcCurves();
  int dur = gs.getDuration_pt();
  int ng = (int)g->controlParam.size();
  put(dur);
  put(ng);
  int n = dur / Synthesizer::NUM_CHUNCK_SAMPLES + 1;
  double tp[VocalTract::NUM_PARAMS], gp[Glottis::MAX_CONTROL_PARAMS];
  for (int i = 0; i <= n; i++)
  {
    double pos_s = (double)i * Synthesizer::NUM_CHUNCK_SAMPLES / SAMPLING_RATE;
    gs.getParams(pos_s, tp, gp);
    putAll(tp, VocalTract::NUM_PARAMS);
    putAll(gp, ng);
  }
  writeOut(outPath);
}

static void cmdTubeSeq(const char *speaker, const char *ges, const char *outPath)
{
  Speaker sp(speaker);
  GesturalScore gs(sp.getVocalTract(), selected(sp));
  bool inRange = true;
  if (!gs.loadGesturesXml(string(ges), inRange)) { fprintf(stderr, "synth: cannot load %s\n", ges); exit(2); }
  gs.calcCurves();
  if (!Synthesizer::gesturalScoreToTubeSequenceFile(&gs, string(outPath))) { exit(3); }
}

static void cmdTubeAudio(const char *speaker, const char *file, const char *outPath)
{
  Speaker sp(speaker);
  TdsModel tds;
  vector<double> audio;
  bool ok = Synthesizer::synthesizeTubeSequence(string(file), selected(sp), &tds, audio);
  put(ok);
  putAll(audio.data(), (int)audio.size());
  writeOut(outPath);
}

static void cmdStatic(const char *speaker, const char *shape, int shortLength, int constF0, const char *outPath)
{
  Speaker sp(speaker);
  VocalTract *vt = sp.getVocalTract();
  int k = vt->getShapeIndex(string(shape));
  if (k < 0) { fprintf(stderr, "synth: no shape %s\n", shape); exit(2); }
  for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { vt->param[i].x = vt->shapes[k].param[i]; }
  vt->calculateAll();
  TdsModel tds;
  vector<double> audio;
  Synthesizer::synthesizeStaticPhoneme(selected(sp), vt, &tds, shortLength != 0, constF0 != 0, audio);
  putAll(audio.data(), (int)audio.size());
  // The state the synthesis leaves.
  for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { put(vt->param[i].x); }
  put(vt->incisorPos_cm);
  writeOut(outPath);
}

static void cmdCopy(const char *inPath, int start, int length, const char *outPath)
{
  ifstream f(inPath, ios::binary);
  vector<double> x;
  double v;
  while (f.read((char *)&v, 8)) { x.push_back(v); }
  Signal16 s(length);
  Synthesizer::copySignal(x, s, start);
  for (int i = 0; i < length; i++) { put(s.x[i]); }
  writeOut(outPath);
}

static void cmdTime(const char *speaker, const char *ges, int reps)
{
  vtlInitialize(speaker);
  static vector<double> a(44100 * 600);
  int n = 0;
  double best = 1e30;
  for (int r = 0; r < reps; r++)
  {
    auto t0 = chrono::steady_clock::now();
    vtlGesturalScoreToAudio(ges, "", a.data(), &n, false);
    auto t1 = chrono::steady_clock::now();
    double ms = chrono::duration<double, milli>(t1 - t0).count();
    if (ms < best) { best = ms; }
  }
  vtlClose();
  printf("\nR %d %.3f\n", n, best);
}

int main(int argc, char **argv)
{
  if (argc < 2) { fprintf(stderr, "usage: synth <command> ...\n"); return 2; }
  string c = argv[1];
  if (c == "speaker" && argc == 4)
  {
    Speaker sp(argv[2]);
    sp.save(string(argv[3]));
  }
  else if (c == "api" && argc == 4) { cmdApi(argv[2], argv[3]); }
  else if (c == "track" && argc == 5) { cmdTrack(argv[2], argv[3], argv[4]); }
  else if (c == "tubeseq" && argc == 5) { cmdTubeSeq(argv[2], argv[3], argv[4]); }
  else if (c == "tubeaudio" && argc == 5) { cmdTubeAudio(argv[2], argv[3], argv[4]); }
  else if (c == "static" && argc == 7) { cmdStatic(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), argv[6]); }
  else if (c == "copy" && argc == 6) { cmdCopy(argv[2], atoi(argv[3]), atoi(argv[4]), argv[5]); }
  else if (c == "time" && argc == 5) { cmdTime(argv[2], argv[3], atoi(argv[4])); }
  else { fprintf(stderr, "synth: bad command\n"); return 2; }
  return 0;
}
