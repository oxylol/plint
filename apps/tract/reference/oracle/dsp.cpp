// Oracle for the dsp part (Signal, Dsp, IirFilter): `dsp <command> <input file>` reads the cases
// of one command from a file of numbers, runs VocalTractLab's C++ on them and prints the results,
// one number per line (%.17g). The Rust test (crates/vtl/tests/dsp.rs) writes the same files and
// runs its port on them; each command's input format is described above its function.

#include <cctype>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define private public
#define protected public
#include "VocalTractLabBackend/Signal.h"
#include "VocalTractLabBackend/Dsp.h"
#include "VocalTractLabBackend/IirFilter.h"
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
  double v;
  if (fscanf(in, "%lf", &v) != 1) { fprintf(stderr, "dsp: bad input\n"); exit(2); }
  return v;
}

static int ri() { return (int)rd(); }

static void out(double v) { printf("%.17g\n", v); }
static void out(ComplexValue z) { out(z.real()); out(z.imag()); }

static void outSignal(ComplexSignal &s)
{
  out(s.N);
  for (int i = 0; i < s.N; i++) { out(s.re[i]); out(s.im[i]); }
}

template<class T> static void outSignal(TemplateSignal<T> &s)
{
  out(s.N);
  for (int i = 0; i < s.N; i++) { out((double)s.x[i]); }
}

static void readSignal(ComplexSignal &s, int n)
{
  s.reset(n);
  for (int i = 0; i < n; i++) { s.re[i] = rd(); s.im[i] = rd(); }
}

static void readSignal(Signal &s, int n)
{
  s.reset(n);
  for (int i = 0; i < n; i++) { s.x[i] = rd(); }
}

// ****************************************************************************
// signal: a program over two signals of each kind (k: 0 Signal, 1 Signal16, 2 Signal32,
// 3 ComplexSignal), each op "code k slot args...". Values for Signal16/32 come as numbers and are
// converted with (int) first. The Rust side only writes programs the C++ can run (no setNewLength on a
// signal that is not empty, see signal.rs).
// ****************************************************************************

// A value read from the input, as an element of a signal: (int) first for the integer signals.
template<class T> static T conv(double v) { return (T)(int)v; }
template<> double conv<double>(double v) { return v; }

template<class T> static void realOp(int code, TemplateSignal<T> *s, int slot)
{
  TemplateSignal<T> &a = s[slot];
  TemplateSignal<T> &b = s[1 - slot];
  switch (code)
  {
  case 0: a.reset(ri()); break;
  case 1: a.setZero(); break;
  case 2: a.setNewLength(ri()); break;
  case 3: a.setMinLength(ri()); break;
  case 4: { int idx = ri(); a.limitIndex(idx); out(idx); break; }
  case 5: { int pos = ri(); double v = rd(); a.setValue(pos, conv<T>(v)); break; }
  case 6: out((double)a.getValue(ri())); break;
  case 7: { T mn, mx; a.getMinMax(mn, mx); out((double)mn); out((double)mx); break; }
  case 8: { int start = ri(); int wrap = ri(); a.writeTo(b, start, wrap != 0); break; }
  case 9: a = b; break;
  case 10: a += b; break;
  case 11: a *= b; break;
  case 12: a *= rd(); break;
  case 13: outSignal(a); break;
  case 14: { int n = ri(); for (int i = 0; i < n; i++) { a.x[i] = conv<T>(rd()); } break; }
  case 15: { int len = ri(); a.dispose(); TemplateSignal<T> fresh(len); a = fresh; break; }
  case 16: a.dispose(); break;
  default: fprintf(stderr, "dsp signal: bad op %d\n", code); exit(2);
  }
}

static void complexOp(int code, ComplexSignal *s, int slot)
{
  ComplexSignal &a = s[slot];
  ComplexSignal &b = s[1 - slot];
  switch (code)
  {
  case 0: a.reset(ri()); break;
  case 1: a.setZero(); break;
  case 2: a.setNewLength(ri()); break;
  case 3: a.setMinLength(ri()); break;
  case 4: { int idx = ri(); a.limitIndex(idx); out(idx); break; }
  case 5: { int pos = ri(); double re = rd(); double im = rd(); a.setValue(pos, re, im); break; }
  case 6:
  {
    int pos = ri();
    out(a.getValue(pos));
    out(a.getMagnitude(pos));
    out(a.getPhase(pos));
    out(a.getRealPart(pos));
    out(a.getImaginaryPart(pos));
    break;
  }
  case 9: a = b; break;
  case 10: a += b; break;
  case 11: a *= b; break;
  case 12: a *= rd(); break;
  case 13: outSignal(a); break;
  case 14: { int n = ri(); for (int i = 0; i < n; i++) { a.re[i] = rd(); a.im[i] = rd(); } break; }
  case 15: { int len = ri(); a.dispose(); ComplexSignal fresh(len); a = fresh; break; }
  case 16: a.dispose(); break;
  case 17: { int pos = ri(); double re = rd(); double im = rd(); a.setValue(pos, ComplexValue(re, im)); break; }
  default: fprintf(stderr, "dsp signal: bad op %d\n", code); exit(2);
  }
}

static void cmdSignal()
{
  Signal s64[2];
  Signal16 s16[2];
  Signal32 s32[2];
  ComplexSignal sc[2];
  while (more())
  {
    int code = ri(), kind = ri(), slot = ri();
    switch (kind)
    {
    case 0: realOp(code, s64, slot); break;
    case 1: realOp(code, s16, slot); break;
    case 2: realOp(code, s32, slot); break;
    case 3: complexOp(code, sc, slot); break;
    }
  }
}

// ****************************************************************************
// fft: cases "kind exponent normalize n (re im)*n"; kind 0 complexFFT, 1 complexIFFT, 2 realFFT,
// 3 realIFFT. Prints the whole signal afterwards.
// ****************************************************************************

static void cmdFft()
{
  while (more())
  {
    int kind = ri(), e = ri(), norm = ri(), n = ri();
    ComplexSignal s;
    readSignal(s, n);
    switch (kind)
    {
    case 0: complexFFT(s, e, norm != 0); break;
    case 1: complexIFFT(s, e, norm != 0); break;
    case 2: realFFT(s, e, norm != 0); break;
    case 3: realIFFT(s, e, norm != 0); break;
    }
    outSignal(s);
  }
}

// ****************************************************************************
// dft: cases "kind length normalize nA A nB B"; kind 0 realDFT(Signal A, ComplexSignal B),
// 1 realIDFT(ComplexSignal A, Signal B), 2 complexDFT(A, B), 3 complexIDFT(A, B). A Signal is n
// values, a ComplexSignal n (re im) pairs. Prints A and B afterwards.
// ****************************************************************************

static void cmdDft()
{
  while (more())
  {
    int kind = ri(), length = ri(), norm = ri();
    Signal ra, rb;
    ComplexSignal ca, cb;
    int na = ri();
    if (kind == 0) { readSignal(ra, na); } else { readSignal(ca, na); }
    int nb = ri();
    if (kind == 1) { readSignal(rb, nb); } else { readSignal(cb, nb); }
    switch (kind)
    {
    case 0: realDFT(ra, cb, length, norm != 0); outSignal(ra); outSignal(cb); break;
    case 1: realIDFT(ca, rb, length, norm != 0); outSignal(ca); outSignal(rb); break;
    case 2: complexDFT(ca, cb, length, norm != 0); outSignal(ca); outSignal(cb); break;
    case 3: complexIDFT(ca, cb, length, norm != 0); outSignal(ca); outSignal(cb); break;
    }
  }
}

// ****************************************************************************
// window: cases "type length" (type as in WindowType). Prints the window.
// ****************************************************************************

static void cmdWindow()
{
  while (more())
  {
    int type = ri(), length = ri();
    Signal w(3);
    getWindow(w, length, (WindowType)type);
    outSignal(w);
  }
}

// ****************************************************************************
// misc: cases "code args": 0 x y → modulo; 1 v → the six scale conversions; 2 n →
// getFrameLengthExponent.
// ****************************************************************************

static void cmdMisc()
{
  while (more())
  {
    int code = ri();
    if (code == 0) { int x = ri(), y = ri(); out(modulo(x, y)); }
    else if (code == 1)
    {
      double v = rd();
      out(HzToBark(v)); out(BarkToHz(v)); out(HzToMel(v)); out(MelToHz(v));
      out(hertzToSemitones(v)); out(semitonesToHertz(v));
    }
    else if (code == 2) { out(getFrameLengthExponent(ri())); }
  }
}

// ****************************************************************************
// energy: cases "kind n values q (start num)*q"; kind 0 Signal (also getMeanSignalPower),
// 1 Signal16 (values converted with (int)).
// ****************************************************************************

static void cmdEnergy()
{
  while (more())
  {
    int kind = ri(), n = ri();
    Signal s(n);
    Signal16 s16(n);
    for (int i = 0; i < n; i++)
    {
      double v = rd();
      if (kind == 0) { s.x[i] = v; } else { s16.x[i] = (signed short)(int)v; }
    }
    int q = ri();
    for (int k = 0; k < q; k++)
    {
      int start = ri(), num = ri();
      if (kind == 0) { out(getSignalEnergy(s, start, num)); out(getMeanSignalPower(s, start, num)); }
      else { out(getSignalEnergy(s16, start, num)); }
    }
  }
}

// ****************************************************************************
// polar: cases "length n (re im)*n": rectangularToPolar, then polarToRectangular on its result,
// then generateNegativeFrequencies on a copy of the input. Prints all three signals.
// ****************************************************************************

static void cmdPolar()
{
  while (more())
  {
    int length = ri(), n = ri();
    ComplexSignal s;
    readSignal(s, n);
    ComplexSignal c;
    c = s;
    rectangularToPolar(s, length);
    outSignal(s);
    polarToRectangular(s, length);
    outSignal(s);
    generateNegativeFrequencies(&c);
    outSignal(c);
  }
}

// ****************************************************************************
// lpc: cases "numSamples values N residual": getLPCCoefficients (prints min(N,255)+1 values),
// and when residual != 0 also getLPCResidual, predictSignal on that residual and
// LPCToPolynomCoefficients (N <= 255 then).
// ****************************************************************************

static void cmdLpc()
{
  while (more())
  {
    int numSamples = ri();
    std::vector<double> signal(numSamples + 1);
    for (int i = 0; i < numSamples; i++) { signal[i] = rd(); }
    int N = ri();
    int residualToo = ri();
    std::vector<double> coeff(300, 0.0);
    getLPCCoefficients(signal.data(), numSamples, coeff.data(), N);
    int M = N > 255 ? 255 : N;
    for (int i = 0; i <= M; i++) { out(coeff[i]); }
    if (residualToo)
    {
      std::vector<double> residual(numSamples + 1), predicted(numSamples + 1), poly(N + 1);
      getLPCResidual(signal.data(), residual.data(), numSamples, coeff.data(), N);
      for (int i = 0; i < numSamples; i++) { out(residual[i]); }
      predictSignal(predicted.data(), residual.data(), numSamples, coeff.data(), N);
      for (int i = 0; i < numSamples; i++) { out(predicted[i]); }
      LPCToPolynomCoefficients(coeff.data(), poly.data(), N);
      for (int i = 0; i <= N; i++) { out(poly[i]); }
    }
  }
}

// ****************************************************************************
// roots: cases "code args": 0 beta gamma → getSquareRoots; 1 N a[0..N] re im → getPolynomValue;
// 2 N a[0..N] → getPolynomRoots (prints N, the roots, a); 3 N a[0..N] → getRealPolynomRoots
// (prints N, numRealRoots, the roots, a).
// ****************************************************************************

static void cmdRoots()
{
  while (more())
  {
    int code = ri();
    if (code == 0)
    {
      double beta = rd(), gamma = rd();
      ComplexValue x0, x1;
      getSquareRoots(beta, gamma, x0, x1);
      out(x0); out(x1);
      continue;
    }
    int N = ri();
    std::vector<double> a(N + 2, 0.0);
    for (int i = 0; i <= N; i++) { a[i] = rd(); }
    if (code == 1)
    {
      double re = rd(), im = rd();
      out(getPolynomValue(a.data(), N, ComplexValue(re, im)));
    }
    else if (code == 2)
    {
      std::vector<ComplexValue> roots(N + 2);
      getPolynomRoots(a.data(), N, roots.data());
      out(N);
      for (int i = 0; i < N; i++) { out(roots[i]); }
      for (int i = 0; i <= N; i++) { out(a[i]); }
    }
    else if (code == 3)
    {
      std::vector<double> roots(N + 2);
      int numRealRoots = -1;
      getRealPolynomRoots(a.data(), N, roots.data(), numRealRoots);
      out(N);
      out(numRealRoots);
      for (int i = 0; i < numRealRoots; i++) { out(roots[i]); }
      for (int i = 0; i <= N; i++) { out(a[i]); }
    }
  }
}

// ****************************************************************************
// complex: cases "ar ai br bi x": std::complex<double> arithmetic as VocalTractLab uses it.
// ****************************************************************************

static void cmdComplex()
{
  while (more())
  {
    double ar = rd(), ai = rd(), br = rd(), bi = rd(), x = rd();
    ComplexValue a(ar, ai), b(br, bi);
    out(a + b); out(a - b); out(a * b); out(a / b); out(-a);
    out(a + x); out(a - x); out(a * x); out(a / x);
    out(x + a); out(x - a); out(x * a); out(x / a);
    out(std::exp(a)); out(std::abs(a)); out(std::arg(a)); out(std::norm(a)); out(std::conj(a));
  }
}

// ****************************************************************************
// iir: a program over two filters, each op "code f args...":
//  0 createUnityFilter | 1 r createSinglePoleLowpass | 2 r createSinglePoleHighpass
//  3 r Q createSecondOrderLowpass | 4 r highpass poles createChebyshev
//  5 order A[33] B[33] setCoefficients | 6 g setGain | 7 v resetBuffers
//  8 n x[n] getOutputSample for each (prints each) | 9 print order, a, b
//  10 r getFrequencyResponse(r) | 11 len spectrum | 12 len SR F0 spectrum at multiples of F0
//  13 cascade combineWithFilter(the other filter) (prints the result) | 14 print pos and buffers
//  15 a new IirFilter()
// ****************************************************************************

static void cmdIir()
{
  IirFilter filter[2];
  while (more())
  {
    int code = ri(), k = ri();
    IirFilter &f = filter[k];
    switch (code)
    {
    case 0: f.createUnityFilter(); break;
    case 1: f.createSinglePoleLowpass(rd()); break;
    case 2: f.createSinglePoleHighpass(rd()); break;
    case 3: { double r = rd(), q = rd(); f.createSecondOrderLowpass(r, q); break; }
    case 4: { double r = rd(); int hp = ri(); int poles = ri(); f.createChebyshev(r, hp != 0, poles); break; }
    case 5:
    {
      int order = ri();
      double A[MAX_IIR_ORDER + 1], B[MAX_IIR_ORDER + 1];
      for (int i = 0; i <= MAX_IIR_ORDER; i++) { A[i] = rd(); }
      for (int i = 0; i <= MAX_IIR_ORDER; i++) { B[i] = rd(); }
      f.setCoefficients(A, B, order);
      break;
    }
    case 6: f.setGain(rd()); break;
    case 7: f.resetBuffers(rd()); break;
    case 8: { int n = ri(); for (int i = 0; i < n; i++) { out(f.getOutputSample(rd())); } break; }
    case 9:
      out(f.order);
      for (int i = 0; i <= MAX_IIR_ORDER; i++) { out(f.a[i]); }
      for (int i = 0; i <= MAX_IIR_ORDER; i++) { out(f.b[i]); }
      break;
    case 10: out(f.getFrequencyResponse(rd())); break;
    case 11: { ComplexSignal s(5); f.getFrequencyResponse(&s, ri()); outSignal(s); break; }
    case 12:
    {
      int len = ri(), sr = ri();
      double f0 = rd();
      ComplexSignal s(5);
      f.getFrequencyResponse(&s, len, sr, f0);
      outSignal(s);
      break;
    }
    case 13: out(f.combineWithFilter(&filter[1 - k], ri() != 0)); break;
    case 14:
      out(f.pos);
      for (int i = 0; i < IIR_BUFFER_LENGTH; i++) { out(f.inputBuffer[i]); }
      for (int i = 0; i < IIR_BUFFER_LENGTH; i++) { out(f.outputBuffer[i]); }
      break;
    case 15: f = IirFilter(); break;
    default: fprintf(stderr, "dsp iir: bad op %d\n", code); exit(2);
    }
  }
}

int main(int argc, char **argv)
{
  if (argc != 3) { fprintf(stderr, "usage: dsp <command> <input file>\n"); return 2; }
  in = fopen(argv[2], "r");
  if (in == NULL) { fprintf(stderr, "dsp: cannot read %s\n", argv[2]); return 2; }
  std::string cmd = argv[1];
  if (cmd == "signal") { cmdSignal(); }
  else if (cmd == "fft") { cmdFft(); }
  else if (cmd == "dft") { cmdDft(); }
  else if (cmd == "window") { cmdWindow(); }
  else if (cmd == "misc") { cmdMisc(); }
  else if (cmd == "energy") { cmdEnergy(); }
  else if (cmd == "polar") { cmdPolar(); }
  else if (cmd == "lpc") { cmdLpc(); }
  else if (cmd == "roots") { cmdRoots(); }
  else if (cmd == "complex") { cmdComplex(); }
  else if (cmd == "iir") { cmdIir(); }
  else { fprintf(stderr, "dsp: unknown command %s\n", argv[1]); return 2; }
  fclose(in);
  return 0;
}
