// Oracle for the tds part (TdsModel, with std::mt19937 and std::normal_distribution as it uses
// them). Every number goes to the output file as the 16 hex digits of its IEEE bits, one per line,
// so the Rust test (crates/vtl/tests/tds.rs) can ask for the last bit. Commands:
//
//   tds rng <n> <out>              the generator alone: raw draws, generate_canonical, normal
//                                  draws (one distribution, and a new one per draw as TdsModel does)
//   tds fake <in> <out>            generate_canonical and normal_distribution on a scripted 32-bit
//                                  generator (edge cases the Mersenne Twister never gives)
//   tds run <scenario> <out> [<matrix file> <constriction file>]
//                                  a scenario of tubes and sources, sample by sample (format below)
//   tds bench <scenario> <repeats> the time of a scenario, printed to stdout (no output file)
//
// The scenario format is described above readScenario(); the Rust test writes it.

#include <chrono>
#include <cmath>
#include <complex>
#include <sstream>
#include <map>
#include <list>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define private public
#define protected public
#include "VocalTractLabBackend/TdsModel.h"
#include "VocalTractLabBackend/Tube.h"
#include "VocalTractLabBackend/IirFilter.h"
#undef private
#undef protected

static FILE *in;
static FILE *out;

static double rd()
{
  double v;
  if (fscanf(in, "%lf", &v) != 1) { fprintf(stderr, "tds: bad input\n"); exit(2); }
  return v;
}

static int ri() { return (int)rd(); }

static void put(double v)
{
  uint64_t b;
  memcpy(&b, &v, 8);
  fprintf(out, "%016llx\n", (unsigned long long)b);
}

static FILE *openOut(const char *name)
{
  FILE *f = fopen(name, "w");
  if (!f) { fprintf(stderr, "tds: cannot write %s\n", name); exit(2); }
  return f;
}

// ****************************************************************************
// rng: for the seeds 10, 5489, 0, 1, 2^32-1 and 123456789, 2000 raw draws each; then from seed 10:
// n raw draws; n generate_canonical; n draws of one normal_distribution(0, 1/sqrt(12)); n draws as
// TdsModel::calcNoiseSample makes them (a new distribution per draw, redrawn outside [-1, 1]) and
// the raw draw after them; 10000 draws of a normal_distribution(1.5, 2.0) from seed 7 with reset()
// before every 7th; 1000 raw draws, seed(10) again, 1000 raw draws.
// ****************************************************************************

static void cmdRng(int n)
{
  const unsigned long seeds[] = { 10, 5489, 0, 1, 4294967295UL, 123456789 };
  for (unsigned long s : seeds)
  {
    std::mt19937 g(s);
    for (int i = 0; i < 2000; i++) { put((double)g()); }
  }

  {
    std::mt19937 g(10);
    for (int i = 0; i < n; i++) { put((double)g()); }
  }
  {
    std::mt19937 g(10);
    for (int i = 0; i < n; i++) { put(std::generate_canonical<double, std::numeric_limits<double>::digits>(g)); }
  }
  {
    std::mt19937 g(10);
    std::normal_distribution<double> nd(0.0, 1.0 / sqrt(12.0));
    for (int i = 0; i < n; i++) { put(nd(g)); }
  }
  {
    std::mt19937 g(10);
    for (int i = 0; i < n; i++)
    {
      std::normal_distribution<double> nd(0.0, 1.0 / sqrt(12.0));
      double x = 0.0;
      do { x = nd(g); } while ((x < -1.0) || (x > 1.0));
      put(x);
    }
    put((double)g());
  }
  {
    std::mt19937 g(7);
    std::normal_distribution<double> nd(1.5, 2.0);
    for (int i = 0; i < 10000; i++)
    {
      if (i % 7 == 0) { nd.reset(); }
      put(nd(g));
    }
  }
  {
    std::mt19937 g(10);
    for (int i = 0; i < 1000; i++) { put((double)g()); }
    g.seed(10);
    for (int i = 0; i < 1000; i++) { put((double)g()); }
  }
}

// ****************************************************************************
// fake: a scripted generator. Input: the number of values and the values (32-bit, as numbers);
// then the number of generate_canonical calls, then the number of normal(0, 1) draws (one
// distribution). Both take their values from the same script, in that order.
// ****************************************************************************

struct ScriptedGenerator
{
  typedef uint32_t result_type;
  std::vector<uint32_t> v;
  size_t at = 0;
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return 0xFFFFFFFFu; }
  result_type operator()()
  {
    if (at >= v.size()) { fprintf(stderr, "tds fake: the script ran out\n"); exit(2); }
    return v[at++];
  }
};

static void cmdFake()
{
  ScriptedGenerator g;
  int count = ri();
  for (int i = 0; i < count; i++) { g.v.push_back((uint32_t)rd()); }
  int numCanonical = ri();
  int numNormal = ri();
  for (int i = 0; i < numCanonical; i++) { put(std::generate_canonical<double, std::numeric_limits<double>::digits>(g)); }
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int i = 0; i < numNormal; i++) { put(nd(g)); }
  put((double)g.at);
}

// ****************************************************************************
// Scenario format (numbers separated by white space):
//   header: turbulenceLosses softWalls generateNoiseSources radiationFromSkin piriformFossa
//           innerLengthCorrections transvelarCoupling solverType constrictionMonitorTubeSection
//           outputMode checkpointEvery checkpointDetail writeFiles numSegments
//   segment: numSamples reset mode filtering
//            key tube: subglottalLength nasalLength fossaLength fossaVolume,
//                      NUM_PHARYNX_MOUTH_SECTIONS x (length area articulator),
//                      incisorPos tongueTipSideElevation velumOpening aspirationStrength_dB
//            glottis: lowerLength upperLength areaBase areaAmp upperRatio period openQuotient
//            pressure source: section ampStart ampEnd
//            flow source: section ampBase ampPulse period
// mode 0: the key tube for the whole segment; mode 1: interpolated from the previous key tube,
// ratio (k+1)/n at sample k. filtering 0/1, or 2: as the synthesizer (not at sample index 0).
// outputMode 0: mouth, nostril, skin and radiated flow per sample; 1: radiated flow and the
// pressure in the first pharynx section. The full state after every checkpointEvery samples
// (0: never) and at the end of each segment; checkpointDetail 1 adds the matrices, the solver's
// index tables and getTube().
// ****************************************************************************

struct KeyTube
{
  double sub, nasal, fossaLen, fossaVol;
  double len[Tube::NUM_PHARYNX_MOUTH_SECTIONS], area[Tube::NUM_PHARYNX_MOUTH_SECTIONS];
  int artic[Tube::NUM_PHARYNX_MOUTH_SECTIONS];
  double incisor, ttse, velum, asp;
};

struct Segment
{
  int n, reset, mode, filtering;
  KeyTube key;
  double gLowLen, gUpLen, gBase, gAmp, gUpRatio;
  int gPeriod;
  double gOq;
  int pSection;
  double pStart, pEnd;
  int fSection;
  double fBase, fPulse;
  int fPeriod;
};

struct Scenario
{
  bool opt[7];
  int solver, monitor, outputMode, checkpointEvery, detail, writeFiles;
  std::vector<Segment> seg;
};

static Scenario readScenario()
{
  Scenario s;
  for (int i = 0; i < 7; i++) { s.opt[i] = ri() != 0; }
  s.solver = ri();
  s.monitor = ri();
  s.outputMode = ri();
  s.checkpointEvery = ri();
  s.detail = ri();
  s.writeFiles = ri();
  int numSegments = ri();
  for (int j = 0; j < numSegments; j++)
  {
    Segment g;
    g.n = ri(); g.reset = ri(); g.mode = ri(); g.filtering = ri();
    KeyTube &k = g.key;
    k.sub = rd(); k.nasal = rd(); k.fossaLen = rd(); k.fossaVol = rd();
    for (int i = 0; i < Tube::NUM_PHARYNX_MOUTH_SECTIONS; i++) { k.len[i] = rd(); k.area[i] = rd(); k.artic[i] = ri(); }
    k.incisor = rd(); k.ttse = rd(); k.velum = rd(); k.asp = rd();
    g.gLowLen = rd(); g.gUpLen = rd(); g.gBase = rd(); g.gAmp = rd(); g.gUpRatio = rd(); g.gPeriod = ri(); g.gOq = rd();
    g.pSection = ri(); g.pStart = rd(); g.pEnd = rd();
    g.fSection = ri(); g.fBase = rd(); g.fPulse = rd(); g.fPeriod = ri();
    s.seg.push_back(g);
  }
  return s;
}

// A glottal pulse in [0, 1] at sample k: a bell 16u^2(1-u)^2 over the open part of the period.
static double pulse(int k, int period, double oq)
{
  if (period <= 0) { return 0.0; }
  double t = (double)(k % period) / (double)period;
  if (t >= oq) { return 0.0; }
  double u = t / oq;
  return 16.0 * u * u * (1.0 - u) * (1.0 - u);
}

static void buildTube(Tube &t, const KeyTube &k)
{
  t.initSubglottalCavity(k.sub);
  t.initNasalCavity(k.nasal);
  t.initPiriformFossa(k.fossaLen, k.fossaVol);
  Tube::Articulator a[Tube::NUM_PHARYNX_MOUTH_SECTIONS];
  for (int i = 0; i < Tube::NUM_PHARYNX_MOUTH_SECTIONS; i++) { a[i] = (Tube::Articulator)k.artic[i]; }
  t.setPharynxMouthGeometry(k.len, k.area, a, k.incisor, k.ttse);
  t.setVelumOpening(k.velum);
  t.setAspirationStrength(k.asp);
}

static void putNoise(const TdsModel::NoiseSource &s)
{
  put(s.isFirstOrder); put(s.cutoffFreq); put(s.targetAmp1kHz); put(s.currentAmp1kHz);
  for (int k = 0; k < TdsModel::NUM_NOISE_BUFFER_SAMPLES; k++) { put(s.inputBuffer[k]); }
  for (int k = 0; k < TdsModel::NUM_NOISE_BUFFER_SAMPLES; k++) { put(s.outputBuffer[k]); }
  put(s.sample);
}

static void putConstriction(const TdsModel::Constriction &c)
{
  put(c.firstSection); put(c.lastSection); put(c.narrowestSection); put(c.obstaclePos);
  put(c.obstacleSection); put(c.area); put(c.flow); put(c.velocity); put(c.cutoffFreq);
  put(c.gain); put(c.fullAmp); put((int)c.articulator);
}

static void putFilter(const IirFilter &f)
{
  put(f.order);
  for (int k = 0; k <= MAX_IIR_ORDER; k++) { put(f.a[k]); }
  for (int k = 0; k <= MAX_IIR_ORDER; k++) { put(f.b[k]); }
  put(f.pos);
  for (int k = 0; k < IIR_BUFFER_LENGTH; k++) { put(f.inputBuffer[k]); }
  for (int k = 0; k < IIR_BUFFER_LENGTH; k++) { put(f.outputBuffer[k]); }
}

static void dumpState(TdsModel *m, long global, int detail)
{
  const int NBC = TdsModel::NUM_BRANCH_CURRENTS;
  put((double)global);
  put(m->position);

  for (int i = 0; i < Tube::NUM_SECTIONS; i++)
  {
    TdsModel::TubeSection &t = m->tubeSection[i];
    put(t.pos); put(t.area); put(t.length); put(t.volume); put((int)t.articulator);
    put(t.pressure); put(t.pressureRate); put(t.currentIn); put(t.currentOut[0]); put(t.currentOut[1]);
    put(t.Mw); put(t.Bw); put(t.Kw); put(t.wallCurrent); put(t.wallCurrentRate); put(t.wallCurrentRate2);
    put(t.L); put(t.C); put(t.R[0]); put(t.R[1]); put(t.S); put(t.alpha); put(t.beta); put(t.D); put(t.E);
    putNoise(t.monopoleSource);
    putNoise(t.dipoleSource);
  }
  putNoise(m->lipsDipoleSource);

  for (int i = 0; i < NBC; i++)
  {
    TdsModel::BranchCurrent &b = m->branchCurrent[i];
    put(b.sourceSection); put(b.targetSection); put(b.magnitude); put(b.magnitudeRate); put(b.noiseMagnitude);
  }
  for (int i = 0; i < NBC; i++) { put(m->solutionVector[i]); }
  for (int i = 0; i < NBC; i++) { put(m->flowVector[i]); }

  if (detail)
  {
    for (int i = 0; i < NBC; i++) { for (int j = 0; j < NBC; j++) { put(m->matrix[i][j]); } }
    for (int i = 0; i < NBC; i++) { for (int j = 0; j < NBC; j++) { put(m->factorizationMatrix[i][j]); } }
  }

  put(m->numConstrictions);
  for (int k = 0; k < m->numConstrictions; k++) { putConstriction(m->constriction[k]); }
  putConstriction(m->constrictionBuffer[(m->position - 1) & TdsModel::CONSTRICTION_BUFFER_SIZE_MASK]);

  put(m->flowSourceAmp); put(m->flowSourceSection); put(m->pressureSourceAmp); put(m->pressureSourceSection);
  put(m->timeStep); put(m->aspirationStrength_dB); put(m->doNetworkInitialization); put(m->SORIterations);
  put(m->glottalBernoulliFactor); put(m->teethPosition); put(m->tongueTipSideElevation);
  put(m->constrictionMonitorTubeSection);

  putFilter(m->glottalToneFilter);
  putFilter(m->transglottalPressureFilter);
  putFilter(m->transvelarCouplingFilter1);
  putFilter(m->transvelarCouplingFilter2);

  std::mt19937 g = m->randomNumberGenerator;
  for (int k = 0; k < 3; k++) { put((double)g()); }

  for (int i = -1; i <= Tube::NUM_SECTIONS; i++) { put(m->getSectionPressure(i)); }
  for (int i = -1; i <= Tube::NUM_SECTIONS; i++)
  {
    double inflow, outflow;
    m->getSectionFlow(i, inflow, outflow);
    put(inflow); put(outflow);
  }

  if (detail)
  {
    for (int i = 0; i < NBC; i++)
    {
      put(m->numFilledRowValues[i]);
      for (int k = 0; k < TdsModel::MAX_CONCERNED_MATRIX_COLUMNS; k++) { put(m->filledRowIndex[i][k]); }
      put(m->numFilledRowValuesSymmetricEnvelope[i]);
      for (int k = 0; k < TdsModel::MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE; k++) { put(m->filledRowIndexSymmetricEnvelope[i][k]); }
      put(m->numFilledColumnValuesSymmetricEnvelope[i]);
      for (int k = 0; k < TdsModel::MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE; k++) { put(m->filledColumnIndexSymmetricEnvelope[i][k]); }
    }

    Tube t;
    m->getTube(&t);
    for (int i = 0; i < Tube::NUM_SECTIONS; i++)
    {
      Tube::Section *s = t.section[i];
      put(s->pos_cm); put(s->area_cm2); put(s->length_cm); put(s->volume_cm3);
      put(s->wallMass_cgs); put(s->wallResistance_cgs); put(s->wallStiffness_cgs); put((int)s->articulator);
    }
    put(t.teethPosition_cm); put(t.aspirationStrength_dB); put(t.tongueTipSideElevation);
  }
}

// Runs the scenario; writes the outputs when `write` (else only times it). Returns the seconds
// spent in proceedTimeStep() in *stepSeconds.
static long runScenario(const Scenario &s, bool write, const char *matrixFile, const char *constrictionFile,
  double *stepSeconds)
{
  TdsModel *tds = new TdsModel();
  TdsModel::Options &o = tds->options;
  o.turbulenceLosses = s.opt[0];
  o.softWalls = s.opt[1];
  o.generateNoiseSources = s.opt[2];
  o.radiationFromSkin = s.opt[3];
  o.piriformFossa = s.opt[4];
  o.innerLengthCorrections = s.opt[5];
  o.transvelarCoupling = s.opt[6];
  o.solverType = (TdsModel::SolverType)s.solver;
  tds->constrictionMonitorTubeSection = s.monitor;

  long total = 0;
  for (const Segment &g : s.seg) { total += g.n; }

  Tube cur;
  Tube prevKey;
  long global = 0;
  double seconds = 0.0;

  for (const Segment &g : s.seg)
  {
    if (g.reset) { tds->resetMotion(); }
    Tube key;
    buildTube(key, g.key);

    for (int k = 0; k < g.n; k++)
    {
      if (g.mode == 0)
      {
        if (k == 0) { cur = key; }
      }
      else
      {
        cur.interpolate(&prevKey, &key, (double)(k + 1) / (double)g.n);
      }

      double p = pulse(k, g.gPeriod, g.gOq);
      double gl[2] = { g.gLowLen, g.gUpLen };
      double ga[2] = { g.gBase + g.gAmp * p, g.gBase + g.gAmp * p * g.gUpRatio };
      cur.setGlottisGeometry(gl, ga);

      bool filtering = (g.filtering == 2) ? (tds->getSampleIndex() != 0) : (g.filtering == 1);
      tds->setTube(&cur, filtering);

      if (g.fSection >= 0) { tds->setFlowSource(g.fBase + g.fPulse * pulse(k, g.fPeriod, 0.6), g.fSection); }
      else { tds->setFlowSource(0.0, -1); }

      double pa = g.pStart + (g.pEnd - g.pStart) * ((double)k / (double)g.n);
      if (g.pSection >= 0) { tds->setPressureSource(pa, g.pSection); }
      else { tds->pressureSourceSection = -1; tds->pressureSourceAmp = 0.0; }

      std::string mf = (s.writeFiles && (global == total - 1)) ? matrixFile : "";
      double mouth, nostril, skin;
      auto t0 = std::chrono::steady_clock::now();
      double radiated = tds->proceedTimeStep(mouth, nostril, skin, mf);
      auto t1 = std::chrono::steady_clock::now();
      seconds += std::chrono::duration<double>(t1 - t0).count();
      global++;

      if (write)
      {
        if (s.outputMode == 0) { put(mouth); put(nostril); put(skin); put(radiated); }
        else { put(radiated); put(tds->getSectionPressure(Tube::FIRST_PHARYNX_SECTION)); }

        if (((s.checkpointEvery > 0) && (global % s.checkpointEvery == 0)) || (k == g.n - 1))
        {
          dumpState(tds, global, s.detail);
        }
      }
    }
    prevKey = key;
  }

  if (s.writeFiles) { tds->saveConstrictionBuffer(constrictionFile); }

  delete tds;
  *stepSeconds = seconds;
  return total;
}

int main(int argc, char **argv)
{
  if (argc < 2) { fprintf(stderr, "usage: tds rng|fake|run|bench ...\n"); return 2; }
  std::string cmd = argv[1];

  if (cmd == "rng" && argc == 4)
  {
    out = openOut(argv[3]);
    cmdRng(atoi(argv[2]));
  }
  else if (cmd == "fake" && argc == 4)
  {
    in = fopen(argv[2], "r");
    if (!in) { fprintf(stderr, "tds: cannot read %s\n", argv[2]); return 2; }
    out = openOut(argv[3]);
    cmdFake();
  }
  else if (cmd == "run" && (argc == 4 || argc == 6))
  {
    in = fopen(argv[2], "r");
    if (!in) { fprintf(stderr, "tds: cannot read %s\n", argv[2]); return 2; }
    Scenario s = readScenario();
    out = openOut(argv[3]);
    double seconds;
    runScenario(s, true, argc == 6 ? argv[4] : "", argc == 6 ? argv[5] : "", &seconds);
  }
  else if (cmd == "bench" && argc == 4)
  {
    in = fopen(argv[2], "r");
    if (!in) { fprintf(stderr, "tds: cannot read %s\n", argv[2]); return 2; }
    Scenario s = readScenario();
    s.writeFiles = 0;
    int repeats = atoi(argv[3]);
    double stepSeconds = 0.0;
    long samples = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; r++)
    {
      double sec;
      samples += runScenario(s, false, "", "", &sec);
      stepSeconds += sec;
    }
    auto t1 = std::chrono::steady_clock::now();
    double total = std::chrono::duration<double>(t1 - t0).count();
    double audio = (double)samples / (double)SAMPLING_RATE;
    // Seconds of computing per second of audio: the whole loop, and proceedTimeStep() alone.
    printf("%.6f %.6f\n", total / audio, stepSeconds / audio);
  }
  else
  {
    fprintf(stderr, "usage: tds rng <n> <out> | fake <in> <out> | run <scenario> <out> [<matrix> <constrictions>] | bench <scenario> <repeats>\n");
    return 2;
  }

  if (out) { fclose(out); }
  return 0;
}
