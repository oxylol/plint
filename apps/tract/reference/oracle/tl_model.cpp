// Oracle for the tl_model part (TlModel, and the complex functions it needs): `tl_model <command>
// <input file>`. The input is whitespace-separated tokens: ints in decimal, doubles as the 16 hex
// digits of their bits (so every input, NaN payloads and signed zeros included, arrives exactly).
// Every result is printed as the 16 hex digits of a double's bits, one per line (ints converted to
// double first), so the Rust test (crates/vtl/tests/tl_model.rs) can ask for every bit.
//   tl_model complexfn <file>   cases "re im": prints csqrt, ccosh, csinh (std::sqrt/cosh/sinh)
//   tl_model run <file>         a program of operations on one TlModel (see cmdRun)
//   tl_model bench <file>       the time getSpectrum takes (see cmdBench; plain decimal numbers)

#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

#define private public
#define protected public
#include "VocalTractLabBackend/TlModel.h"
#undef private
#undef protected

static FILE *in;

static bool more()
{
  int c;
  while ((c = fgetc(in)) != EOF)
  {
    if (!isspace(c)) { ungetc(c, in); return true; }
  }
  return false;
}

static double rd()
{
  unsigned long long u;
  if (fscanf(in, "%llx", &u) != 1) { fprintf(stderr, "tl_model: bad double\n"); exit(2); }
  double v;
  memcpy(&v, &u, 8);
  return v;
}

static int ri()
{
  int v;
  if (fscanf(in, "%d", &v) != 1) { fprintf(stderr, "tl_model: bad int\n"); exit(2); }
  return v;
}

static void out(double v)
{
  unsigned long long u;
  memcpy(&u, &v, 8);
  printf("%016llx\n", u);
}

static void out(ComplexValue z) { out(z.real()); out(z.imag()); }

static void out(const Matrix2x2 &m) { out(m.A); out(m.B); out(m.C); out(m.D); }

// ****************************************************************************
// complexfn: cases "re im".
// ****************************************************************************

static void cmdComplexFn()
{
  while (more())
  {
    double re = rd(), im = rd();
    ComplexValue z(re, im);
    out(std::sqrt(z));
    out(std::cosh(z));
    out(std::sinh(z));
  }
}

// ****************************************************************************
// run: a program of operations on one TlModel, each "code args...":
//  0 a new TlModel (on zeroed memory, so that the members its constructor leaves alone, which
//    the C++ reads for spectra of 8 points or fewer, are 0 as in the port)
//  1 options: radiation boundaryLayer heatConduction softWalls hagenResistance
//    innerLengthCorrections lumpedElements paranasalSinuses piriformFossa staticPressureDrops (ints)
//  2 tube.setPharynxMouthGeometry: 40 lengths, 40 areas, 40 articulators (ints), incisorPos, ttse
//  3 tube.setGlottisGeometry: l0 l1 a0 a1     4 tube.setVelumOpening a     5 tube.setGlottisArea a
//  6 k area length volume wallMass wallStiffness wallResistance: set the fields of tube section k
//  7 setLungPressure p                        8 type length section: getSpectrum, prints N and N values
//  9 getMeanFlow p                            10 getMostConstrictedSection
//  11 maxF: getFormants, prints numFormants, freq[maxF], bw[maxF] (-1 before), the three flags
//  12 exponent: getImpulseResponse, prints N and N values
//  13 length: getImpulseResponseWindow, prints N and N values
//  14 freqIndex: getMatrixProduct of every section, then the fossa, nose and mouth impedances
//  15 area: getCircumference                  16 omega section: getSectionMatrix
//  17 omega area: getRadiationImpedance       18 omega A1 A2: getJunctionImpedance
//  19 omega: getRadiationCharacteristic       20 omega section: getLumpedSectionImpedances
//  21|22|23|24 freqIndex section: getInputImpedance | getOutputImpedance | getPressureSourceTF |
//    getFlowSourceTF                          25 teeth ttse: set the tube's two positions
// ****************************************************************************

static TlModel *model = NULL;

static void newModel()
{
  if (model != NULL)
  {
    model->~TlModel();
    free(model);
  }
  void *mem = calloc(1, sizeof(TlModel));
  if (mem == NULL) { fprintf(stderr, "tl_model: no memory\n"); exit(2); }
  model = new (mem) TlModel();
}

static void cmdRun()
{
  const int NPM = Tube::NUM_PHARYNX_MOUTH_SECTIONS;
  newModel();
  while (more())
  {
    int code = ri();
    TlModel &m = *model;
    Tube &t = m.tube;
    switch (code)
    {
    case 0: newModel(); break;
    case 1:
    {
      TlModel::Options &o = m.options;
      o.radiation = (TlModel::RadiationType)ri();
      o.boundaryLayer = ri() != 0;
      o.heatConduction = ri() != 0;
      o.softWalls = ri() != 0;
      o.hagenResistance = ri() != 0;
      o.innerLengthCorrections = ri() != 0;
      o.lumpedElements = ri() != 0;
      o.paranasalSinuses = ri() != 0;
      o.piriformFossa = ri() != 0;
      o.staticPressureDrops = ri() != 0;
      break;
    }
    case 2:
    {
      double len[NPM], area[NPM];
      Tube::Articulator art[NPM];
      for (int i = 0; i < NPM; i++) { len[i] = rd(); }
      for (int i = 0; i < NPM; i++) { area[i] = rd(); }
      for (int i = 0; i < NPM; i++) { art[i] = (Tube::Articulator)ri(); }
      double incisor = rd(), ttse = rd();
      t.setPharynxMouthGeometry(len, area, art, incisor, ttse);
      break;
    }
    case 3:
    {
      double len[2], area[2];
      len[0] = rd(); len[1] = rd(); area[0] = rd(); area[1] = rd();
      t.setGlottisGeometry(len, area);
      break;
    }
    case 4: t.setVelumOpening(rd()); break;
    case 5: t.setGlottisArea(rd()); break;
    case 6:
    {
      int k = ri();
      Tube::Section *s = t.section[k];
      s->area_cm2 = rd();
      s->length_cm = rd();
      s->volume_cm3 = rd();
      s->wallMass_cgs = rd();
      s->wallStiffness_cgs = rd();
      s->wallResistance_cgs = rd();
      break;
    }
    case 7: m.setLungPressure(rd()); break;
    case 8:
    {
      int type = ri(), len = ri(), section = ri();
      ComplexSignal s;
      m.getSpectrum((TlModel::SpectrumType)type, &s, len, section);
      out((double)s.N);
      for (int i = 0; i < s.N; i++) { out(s.re[i]); out(s.im[i]); }
      break;
    }
    case 9: out(m.getMeanFlow(rd())); break;
    case 10: out((double)m.getMostConstrictedSection()); break;
    case 11:
    {
      int maxF = ri();
      double *freq = new double[maxF > 0 ? maxF : 1];
      double *bw = new double[maxF > 0 ? maxF : 1];
      for (int i = 0; i < maxF; i++) { freq[i] = -1.0; bw[i] = -1.0; }
      int numFormants = -1;
      bool friction = false, closure = false, nasal = false;
      m.getFormants(freq, bw, numFormants, maxF, friction, closure, nasal);
      out((double)numFormants);
      for (int i = 0; i < maxF; i++) { out(freq[i]); }
      for (int i = 0; i < maxF; i++) { out(bw[i]); }
      out(friction ? 1.0 : 0.0);
      out(closure ? 1.0 : 0.0);
      out(nasal ? 1.0 : 0.0);
      delete[] freq;
      delete[] bw;
      break;
    }
    case 12:
    {
      Signal s;
      m.getImpulseResponse(&s, ri());
      out((double)s.N);
      for (int i = 0; i < s.N; i++) { out(s.x[i]); }
      break;
    }
    case 13:
    {
      Signal s;
      m.getImpulseResponseWindow(&s, ri());
      out((double)s.N);
      for (int i = 0; i < s.N; i++) { out(s.x[i]); }
      break;
    }
    case 14:
    {
      int f = ri();
      for (int k = 0; k < Tube::NUM_SECTIONS; k++) { out(m.getMatrixProduct(k, f)); }
      out(m.getFossaInputImpedance(f));
      out(m.getNoseRadiationImpedance(f));
      out(m.getMouthRadiationImpedance(f));
      break;
    }
    case 15: out(TlModel::getCircumference(rd())); break;
    case 16: { double w = rd(); int k = ri(); out(m.getSectionMatrix(w, k)); break; }
    case 17: { double w = rd(), a = rd(); out(m.getRadiationImpedance(w, a)); break; }
    case 18: { double w = rd(), a1 = rd(), a2 = rd(); out(m.getJunctionImpedance(w, a1, a2)); break; }
    case 19: out(m.getRadiationCharacteristic(rd())); break;
    case 20:
    {
      double w = rd();
      int k = ri();
      ComplexValue za, zb;
      m.getLumpedSectionImpedances(w, t.section[k], za, zb);
      out(za);
      out(zb);
      break;
    }
    case 21: { int f = ri(), k = ri(); out(m.getInputImpedance(f, k)); break; }
    case 22: { int f = ri(), k = ri(); out(m.getOutputImpedance(f, k)); break; }
    case 23: { int f = ri(), k = ri(); out(m.getPressureSourceTF(f, k)); break; }
    case 24: { int f = ri(), k = ri(); out(m.getFlowSourceTF(f, k)); break; }
    case 25: t.teethPosition_cm = rd(); t.tongueTipSideElevation = rd(); break;
    default: fprintf(stderr, "tl_model run: bad op %d\n", code); exit(2);
    }
  }
}

// ****************************************************************************
// bench: cases "repeats length lumped" (ints): the seconds one getSpectrum(FLOW_SOURCE_TF) takes
// with a new area in one mouth section before each call (all matrices again), then with the tube
// unchanged (the transfer function only), and of one new TlModel. Plain decimal numbers.
// ****************************************************************************

static double now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void cmdBench()
{
  while (more())
  {
    int repeats = ri(), len = ri(), lumped = ri();
    double t0 = now();
    TlModel *m = new TlModel();
    double tNew = now() - t0;
    m->options.lumpedElements = lumped != 0;
    ComplexSignal s;
    m->getSpectrum(TlModel::FLOW_SOURCE_TF, &s, len, Tube::FIRST_PHARYNX_SECTION);
    t0 = now();
    for (int i = 0; i < repeats; i++)
    {
      m->tube.pharynxMouthSection[20].area_cm2 = 1.0 + i * 1e-6;
      m->getSpectrum(TlModel::FLOW_SOURCE_TF, &s, len, Tube::FIRST_PHARYNX_SECTION);
    }
    double tChanged = (now() - t0) / repeats;
    t0 = now();
    for (int i = 0; i < repeats; i++)
    {
      m->getSpectrum(TlModel::FLOW_SOURCE_TF, &s, len, Tube::FIRST_PHARYNX_SECTION);
    }
    double tSame = (now() - t0) / repeats;
    printf("%.9f %.9f %.9f\n", tChanged, tSame, tNew);
    delete m;
  }
}

int main(int argc, char **argv)
{
  if (argc != 3) { fprintf(stderr, "usage: tl_model complexfn|run|bench <input file>\n"); return 2; }
  in = fopen(argv[2], "r");
  if (in == NULL) { fprintf(stderr, "tl_model: cannot read %s\n", argv[2]); return 2; }
  std::string cmd = argv[1];
  if (cmd == "complexfn") { cmdComplexFn(); }
  else if (cmd == "run") { cmdRun(); }
  else if (cmd == "bench") { cmdBench(); }
  else { fprintf(stderr, "tl_model: unknown command %s\n", argv[1]); return 2; }
  fclose(in);
  return 0;
}
