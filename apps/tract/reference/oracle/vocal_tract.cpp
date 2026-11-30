// Oracle for the `vocal_tract` part of the port: Surface and VocalTract. Results that are many
// numbers per frame (about 60,000) are written to a binary file as raw IEEE doubles (an exact
// round trip, like %.17g, but a tenth of the size): sections of [count, values...], in the order
// that crates/vtl/tests/vocal_tract.rs builds them. Text results are "R ..." lines on stdout.
//   vocal_tract frames <speaker> <script> <out.bin>   calculateAll() for each frame and dump all
//       script: "S k" (the parameters of shape k), "P v0 .. v18" (explicit), "X" (the next frame
//       also dumps the normals and the paint sequence of all surfaces)
//   vocal_tract time <speaker> <script> <reps>         ms per calculateAll() over the frames
//   vocal_tract xml <speaker|-> <out.xml>              writeToXml ('-': the default vocal tract)
//   vocal_tract xml-mod <speaker> <script> <out.xml>   set every anatomy number, parameter limit and
//       shape value from the script (in the order of anatomyValues()), then writeToXml
//   vocal_tract read <file> <tag> <out.bin>            new VocalTract, readFromXml of a speaker file
//       (tag "speaker") or a <vocal_tract_model> file; prints the exception and dumps the state
//   vocal_tract limits <speaker> <script> <out.bin>    limitEllipsePos, tongue side functions,
//       getPharynxBackX on given input: "E cx cy rx ry ax ay n x0 y0 ..", "T v", "B y"
//   vocal_tract export <speaker> <shape> <out.svg> <out.txt>   exportTractContourSvg, exportCrossSections

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <list>
#include <iomanip>
#include <algorithm>

#define private public
#define protected public
#include "VocalTractLabBackend/VocalTract.h"
#include "VocalTractLabBackend/Surface.h"
#include "VocalTractLabBackend/Tube.h"
#include "VocalTractLabBackend/XmlNode.h"
#include "VocalTractLabBackend/XmlHelper.h"
#include "VocalTractLabBackend/XmlExceptions.h"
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
};

// The binary output: sections of [count, values...].
static FILE *out = NULL;
static vector<double> sec;
static void S() { sec.clear(); }
static void D(double x) { sec.push_back(x); }
static void P2(Point2D p) { D(p.x); D(p.y); }
static void P3(Point3D p) { D(p.x); D(p.y); D(p.z); }
static void E()
{
  double n = (double)sec.size();
  fwrite(&n, sizeof(double), 1, out);
  if (!sec.empty()) { fwrite(sec.data(), sizeof(double), sec.size(), out); }
}

static void openOut(const char *path)
{
  out = fopen(path, "wb");
  if (out == NULL) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
}

static VocalTract *loadSpeaker(const char *path)
{
  VocalTract *vt = new VocalTract();
  if (strcmp(path, "-") != 0)
  {
    try { vt->readFromXml(string(path)); }
    catch (std::string &e) { fprintf(stderr, "%s\n", e.c_str()); exit(2); }
  }
  return vt;
}

// ****************************************************************************
// All numbers of the anatomy, the parameter limits and the shapes, in a fixed order.
// ****************************************************************************

static vector<double*> anatomyValues(VocalTract *vt)
{
  vector<double*> v;
  VocalTract::Anatomy &a = vt->anatomy;
  int i;
  for (i = 0; i < VocalTract::NUM_PALATE_RIBS; i++)
  {
    v.push_back(&a.palatePoints[i].x); v.push_back(&a.palatePoints[i].z);
    v.push_back(&a.palateAngle_deg[i]); v.push_back(&a.palateHeight_cm[i]);
    v.push_back(&a.upperTeethHeight_cm[i]); v.push_back(&a.upperTeethWidthTop_cm[i]);
    v.push_back(&a.upperTeethWidthBottom_cm[i]);
  }
  v.push_back(&a.jawFulcrum.x); v.push_back(&a.jawFulcrum.y);
  v.push_back(&a.jawRestPos.x); v.push_back(&a.jawRestPos.y);
  v.push_back(&a.toothRootLength_cm);
  for (i = 0; i < VocalTract::NUM_JAW_RIBS; i++)
  {
    v.push_back(&a.jawPoints[i].x); v.push_back(&a.jawPoints[i].z);
    v.push_back(&a.jawAngle_deg[i]); v.push_back(&a.jawHeight_cm[i]);
    v.push_back(&a.lowerTeethHeight_cm[i]); v.push_back(&a.lowerTeethWidthTop_cm[i]);
    v.push_back(&a.lowerTeethWidthBottom_cm[i]);
  }
  v.push_back(&a.tongueTipRadius_cm); v.push_back(&a.tongueCenterRadiusX_cm); v.push_back(&a.tongueCenterRadiusY_cm);
  v.push_back(&a.tongueRootTrxSlope); v.push_back(&a.tongueRootTrxIntercept);
  v.push_back(&a.tongueRootTrySlope); v.push_back(&a.tongueRootTryIntercept);
  v.push_back(&a.lipsWidth_cm);
  v.push_back(&a.uvulaWidth_cm); v.push_back(&a.uvulaHeight_cm); v.push_back(&a.uvulaDepth_cm);
  for (i = 0; i < VocalTract::NUM_VELUM_RIBS - 1; i++)
  {
    v.push_back(&a.velumLowPoints[i].x); v.push_back(&a.velumLowPoints[i].y);
    v.push_back(&a.velumMidPoints[i].x); v.push_back(&a.velumMidPoints[i].y);
    v.push_back(&a.velumHighPoints[i].x); v.push_back(&a.velumHighPoints[i].y);
  }
  v.push_back(&a.maxNasalPortArea_cm2);
  v.push_back(&a.pharynxFulcrum.x); v.push_back(&a.pharynxFulcrum.y);
  v.push_back(&a.pharynxRotationAngle_deg); v.push_back(&a.pharynxTopRibY_cm);
  v.push_back(&a.pharynxUpperDepth_cm); v.push_back(&a.pharynxLowerDepth_cm); v.push_back(&a.pharynxBackWidth_cm);
  v.push_back(&a.epiglottisWidth_cm); v.push_back(&a.epiglottisHeight_cm);
  v.push_back(&a.epiglottisDepth_cm); v.push_back(&a.epiglottisAngle_deg);
  v.push_back(&a.larynxUpperDepth_cm); v.push_back(&a.larynxLowerDepth_cm);
  for (i = 0; i < 8; i++)
  {
    v.push_back(&a.larynxWidePoints[i].x); v.push_back(&a.larynxWidePoints[i].y);
    v.push_back(&a.larynxNarrowPoints[i].x); v.push_back(&a.larynxNarrowPoints[i].y);
  }
  v.push_back(&a.piriformFossaLength_cm); v.push_back(&a.piriformFossaVolume_cm3);
  v.push_back(&a.subglottalCavityLength_cm); v.push_back(&a.nasalCavityLength_cm);
  for (i = 0; i < VocalTract::NUM_PARAMS; i++)
  {
    v.push_back(&a.positiveVelocityFactor[i]); v.push_back(&a.negativeVelocityFactor[i]);
    v.push_back(&vt->param[i].min); v.push_back(&vt->param[i].max); v.push_back(&vt->param[i].neutral);
  }
  for (size_t k = 0; k < vt->shapes.size(); k++)
  {
    for (i = 0; i < VocalTract::NUM_PARAMS; i++) { v.push_back(&vt->shapes[k].param[i]); }
  }
  return v;
}

// ****************************************************************************
// The state after a calculation.
// ****************************************************************************

static const int TILE_SURFACES[11] =
{
  VocalTract::UPPER_COVER, VocalTract::UPPER_TEETH, VocalTract::UPPER_LIP, VocalTract::UVULA,
  VocalTract::LOWER_COVER, VocalTract::LOWER_TEETH, VocalTract::LOWER_LIP, VocalTract::EPIGLOTTIS,
  VocalTract::LEFT_COVER, VocalTract::RADIATION, VocalTract::TONGUE
};

static void dumpLineStrip2D(LineStrip2D &l)
{
  S(); D(l.getNumPoints());
  for (int i = 0; i < l.getNumPoints(); i++) { P2(l.getControlPoint(i)); }
  E();
}

static void dumpLineStrip3D(LineStrip3D &l)
{
  S(); D(l.getNumPoints());
  for (int i = 0; i < l.getNumPoints(); i++) { P3(l.getControlPoint(i)); }
  E();
}

static void dumpProfiles(VocalTract *vt, Point2D P, Point2D v, bool considerTongue)
{
  double upper[VocalTract::NUM_PROFILE_SAMPLES];
  double lower[VocalTract::NUM_PROFILE_SAMPLES];
  Tube::Articulator art;
  vt->getCrossProfiles(P, v, upper, lower, considerTongue, art);
  S();
  for (int k = 0; k < VocalTract::NUM_PROFILE_SAMPLES; k++) { D(upper[k]); }
  for (int k = 0; k < VocalTract::NUM_PROFILE_SAMPLES; k++) { D(lower[k]); }
  D((int)art);
  E();
}

static void dumpFrame(VocalTract *vt, bool render)
{
  int i, k, x, y;
  const int NCP = VocalTract::NUM_CENTERLINE_POINTS;

  // The parameters.
  S();
  for (i = 0; i < VocalTract::NUM_PARAMS; i++) { D(vt->param[i].x); D(vt->param[i].limitedX); }
  E();

  // Every vertex of every surface.
  for (k = 0; k < VocalTract::NUM_SURFACES; k++)
  {
    Surface *s = &vt->surface[k];
    S(); D(s->numRibs); D(s->numRibPoints);
    for (i = 0; i < s->numVertices; i++) { P3(s->vertex[i].coord); }
    E();
  }

  // The tile tables of the surfaces that are intersected.
  for (k = 0; k < 11; k++)
  {
    Surface *s = &vt->surface[TILE_SURFACES[k]];
    S();
    D(s->numTilesX); D(s->numTilesY);
    D(s->leftBorder); D(s->rightBorder); D(s->bottomBorder); D(s->topBorder);
    D(s->tileWidth); D(s->tileHeight);
    for (x = 0; x < s->numTilesX; x++)
    {
      for (y = 0; y < s->numTilesY; y++)
      {
        D(s->tile[x][y].numTriangles);
        for (i = 0; i < s->tile[x][y].numTriangles; i++) { D(s->tile[x][y].triangle[i]); }
      }
    }
    E();
  }

  // The outlines, the lip corner paths and the gum edges.
  dumpLineStrip2D(vt->upperOutline);
  dumpLineStrip2D(vt->lowerOutline);
  dumpLineStrip2D(vt->tongueOutline);
  dumpLineStrip2D(vt->epiglottisOutline);
  dumpLineStrip3D(vt->wideLipCornerPath);
  dumpLineStrip3D(vt->narrowLipCornerPath);
  dumpLineStrip3D(vt->lipCornerPath);

  S();
  for (i = 0; i < VocalTract::NUM_JAW_RIBS; i++)
  {
    P3(vt->upperGumsInnerEdge[i]); P3(vt->upperGumsOuterEdge[i]);
    P3(vt->lowerGumsInnerEdge[i]); P3(vt->lowerGumsOuterEdge[i]);
    P3(vt->lowerGumsInnerEdgeOrig[i]); P3(vt->lowerGumsOuterEdgeOrig[i]);
  }
  E();

  // The tongue ribs (minY and maxY are never set for the static ribs).
  S();
  for (i = 0; i < VocalTract::NUM_TONGUE_RIBS; i++)
  {
    VocalTract::TongueRib &r = vt->tongueRib[i];
    P2(r.point); D(r.leftSideHeight); D(r.rightSideHeight);
    P2(r.left); P2(r.right); P2(r.normal); D(r.minX); D(r.maxX);
    if (i < VocalTract::NUM_DYNAMIC_TONGUE_RIBS) { D(r.minY); D(r.maxY); }
  }
  E();

  // The rough center line (its "reserved" is never set) and the center line.
  S();
  for (i = 0; i < NCP; i++)
  {
    VocalTract::CenterLinePoint &c = vt->roughCenterLine[i];
    P2(c.point); P2(c.normal); D(c.pos); D(c.min); D(c.max);
  }
  E();

  S();
  for (i = 0; i < NCP; i++)
  {
    VocalTract::CenterLinePoint &c = vt->centerLine[i];
    P2(c.point); P2(c.normal); D(c.pos); D(c.min); D(c.max); D(c.reserved);
  }
  D(vt->centerLineLength);
  E();

  // The cross-sections.
  S();
  for (i = 0; i < NCP; i++)
  {
    VocalTract::CrossSection &c = vt->crossSection[i];
    D(c.area); D(c.circ); D(c.pos); D((int)c.articulator);
  }
  E();

  // The profiles of all cross-sections, and of the tongue ribs without the tongue.
  for (i = 0; i < NCP; i++) { dumpProfiles(vt, vt->centerLine[i].point, vt->centerLine[i].normal, true); }
  for (i = 1; i < VocalTract::NUM_TONGUE_RIBS; i++) { dumpProfiles(vt, vt->tongueRib[i].point, vt->tongueRib[i].normal, false); }

  // The tube sections, the nasal port and the incisors.
  S();
  for (i = 0; i < VocalTract::NUM_TUBE_SECTIONS; i++)
  {
    VocalTract::TubeSection &t = vt->tubeSection[i];
    D(t.area); D(t.circ); D(t.pos); D(t.length); D((int)t.articulator);
  }
  D(vt->nasalPortPos_cm); D(vt->nasalPortArea_cm2); D(vt->incisorPos_cm);
  E();

  // The tube.
  {
    Tube tube;
    vt->getTube(&tube);
    S();
    for (i = 0; i < Tube::NUM_SECTIONS; i++)
    {
      Tube::Section *ts = tube.section[i];
      D(ts->pos_cm); D(ts->area_cm2); D(ts->length_cm); D(ts->volume_cm3);
      D(ts->wallMass_cgs); D(ts->wallStiffness_cgs); D(ts->wallResistance_cgs); D((int)ts->articulator);
    }
    D(tube.teethPosition_cm); D(tube.aspirationStrength_dB); D(tube.tongueTipSideElevation);
    D(tube.getVelumOpening_cm2());
    double a, b, c, d;
    tube.getStaticTubeDimensions(a, b, c, d);
    D(a); D(b); D(c); D(d);
    E();
  }

  // getHyoidTongueTangent, getCenterLinePos, getCutVector, the EMA points.
  {
    Point2D H, T;
    vt->getHyoidTongueTangent(H, T);
    S(); P2(H); P2(T); E();
  }

  S();
  for (i = 0; i < VocalTract::NUM_TONGUE_RIBS + 3; i++)
  {
    Point2D Q;
    if (i < VocalTract::NUM_TONGUE_RIBS) { Q = vt->tongueRib[i].point; }
    else if (i == VocalTract::NUM_TONGUE_RIBS) { Q.set(0.0, 0.0); }
    else if (i == VocalTract::NUM_TONGUE_RIBS + 1) { Q.set(100.0, 100.0); }
    else { Q.set(-100.0, -100.0); }
    int bestIndex;
    double bestT;
    double pos = vt->getCenterLinePos(Q, bestIndex, bestT);
    D(pos); D(bestIndex); D(bestT);
  }
  E();

  S();
  for (i = 0; i <= 50; i++)
  {
    Point2D P, v;
    vt->getCutVector(-0.5 + (vt->centerLineLength + 1.0)*(double)i / 50.0, P, v);
    P2(P); P2(v);
  }
  E();

  S();
  for (i = 0; i < (int)vt->emaPoints.size(); i++) { P3(vt->getEmaPointCoord(i)); }
  for (i = 0; i < VocalTract::NUM_EMA_SURFACES; i++)
  {
    int mn = -7, mx = -7;
    vt->getEmaSurfaceVertexRange(i, &mn, &mx);
    D(mn); D(mx);
  }
  E();

  // Raw cuts at some center line points.
  {
    const int MAX_RAW = 4096;
    vector<double> cutData(MAX_RAW * 8);
    for (i = 0; i < NCP; i += 16)
    {
      int n = vt->getRawCuts(vt->centerLine[i].point, vt->centerLine[i].normal, cutData.data(), MAX_RAW);
      S(); D(n);
      for (k = 0; k < n * 8; k++) { D(cutData[k]); }
      E();
    }
  }

  // Rendering: the normals and the paint sequence of all surfaces.
  if (render)
  {
    double matrix[16] = { 0.9, 0.1, -0.2, 0.0, 0.05, 0.8, 0.3, 0.001, 0.2, -0.3, 0.7, 0.002, 0.5, -0.4, -3.0, 1.0 };
    for (k = 0; k < VocalTract::NUM_SURFACES; k++)
    {
      Surface *s = &vt->surface[k];
      s->calculateNormals();
      S();
      for (i = 0; i < s->numTriangles; i++)
      {
        Surface::Triangle &t = s->triangle[i];
        P3(t.cornerNormal[0]); P3(t.cornerNormal[1]); P3(t.cornerNormal[2]); P3(t.planeNormal); D(t.area);
      }
      for (x = 0; x < s->numRibs; x++) { for (y = 0; y < s->numRibPoints; y++) { P3(s->getNormal(x, y)); } }
      s->flipNormals();
      for (x = 0; x < s->numRibs; x++) { for (y = 0; y < s->numRibPoints; y++) { P3(s->getNormal(x, y)); } }
      s->calculatePaintSequence(matrix);
      for (i = 0; i < s->numTriangles; i++) { D(s->sequence[i]); D(s->triangle[i].distance); }
      s->reversePaintSequence();
      for (i = 0; i < s->numTriangles; i++) { D(s->sequence[i]); }
      E();
    }
  }
}

// ****************************************************************************

static int frames(int argc, char **argv, bool timing)
{
  if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
  VocalTract *vt = loadSpeaker(argv[2]);
  In in(argv[3]);

  // Read all frames first.
  vector<vector<double> > params;
  vector<bool> render;
  bool nextRender = false;
  while (in.more())
  {
    string t = in.s();
    vector<double> p(VocalTract::NUM_PARAMS);
    if (t == "X") { nextRender = true; continue; }
    if (t == "S")
    {
      int k = in.n();
      for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { p[i] = vt->shapes[k].param[i]; }
    }
    else if (t == "P")
    {
      for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { p[i] = in.d(); }
    }
    else { fprintf(stderr, "bad token %s\n", t.c_str()); return 2; }
    params.push_back(p);
    render.push_back(nextRender);
    nextRender = false;
  }

  if (timing)
  {
    int reps = atoi(argv[4]);
    auto t0 = chrono::steady_clock::now();
    for (int r = 0; r < reps; r++)
    {
      for (size_t f = 0; f < params.size(); f++)
      {
        vt->setParams(params[f].data());
        vt->calculateAll();
      }
    }
    auto t1 = chrono::steady_clock::now();
    double ms = chrono::duration<double, milli>(t1 - t0).count();
    printf("R time %.17g %d\n", ms / (double)(reps * params.size()), (int)(reps * params.size()));
    return 0;
  }

  openOut(argv[4]);
  for (size_t f = 0; f < params.size(); f++)
  {
    vt->setParams(params[f].data());
    vt->calculateAll();
    dumpFrame(vt, render[f]);
  }
  fclose(out);
  return 0;
}

static int xml(int argc, char **argv)
{
  if (argc < 4) { return 2; }
  VocalTract *vt = loadSpeaker(argv[2]);
  ofstream os(argv[3], ios::binary);
  vt->writeToXml(os, 0);
  return 0;
}

static int xmlMod(int argc, char **argv)
{
  if (argc < 5) { return 2; }
  VocalTract *vt = loadSpeaker(argv[2]);
  In in(argv[3]);
  vector<double*> v = anatomyValues(vt);
  for (size_t i = 0; i < v.size() && in.more(); i++) { *v[i] = in.d(); }
  ofstream os(argv[4], ios::binary);
  vt->writeToXml(os, 2);
  return 0;
}

static int readCmd(int argc, char **argv)
{
  if (argc < 5) { return 2; }
  VocalTract *vt = new VocalTract();
  string tag = argv[3];
  string msg = "ok";
  try
  {
    if (tag == "speaker") { vt->readFromXml(string(argv[2])); }
    else
    {
      XmlNode *root = xmlParseFile(string(argv[2]), tag);
      if (root == NULL) { msg = "no root"; }
      else { vt->readFromXml(*root); }
    }
  }
  catch (XmlAttributeNotFound &e) { msg = "XmlAttributeNotFound"; }
  catch (XmlBadAttribute &e) { msg = "XmlBadAttribute"; }
  catch (XmlException &e) { msg = string("XmlException ") + e.what(); }
  catch (std::string &e) { msg = "string " + e; }
  catch (const char *e) { msg = string("char* ") + e; }
  catch (...) { msg = "unknown"; }
  printf("R %s\n", msg.c_str());

  // The names of the parameters and shapes.
  for (int i = 0; i < VocalTract::NUM_PARAMS; i++)
  {
    printf("R param %s|%s|%s\n", vt->param[i].name.c_str(), vt->param[i].description.c_str(), vt->param[i].unit.c_str());
  }
  for (size_t k = 0; k < vt->shapes.size(); k++) { printf("R shape %s\n", vt->shapes[k].name.c_str()); }

  openOut(argv[4]);
  vector<double*> v = anatomyValues(vt);
  S();
  for (size_t i = 0; i < v.size(); i++) { D(*v[i]); }
  D(vt->anatomy.automaticTongueRootCalc ? 1 : 0);
  for (int i = 0; i < VocalTract::NUM_PARAMS; i++) { D(vt->param[i].x); D(vt->param[i].limitedX); }
  E();
  // The reference surfaces.
  const int REF[9] =
  {
    VocalTract::NARROW_LARYNX_FRONT, VocalTract::NARROW_LARYNX_BACK, VocalTract::WIDE_LARYNX_FRONT,
    VocalTract::WIDE_LARYNX_BACK, VocalTract::EPIGLOTTIS_ORIGINAL, VocalTract::PALATE, VocalTract::MANDIBLE,
    VocalTract::UPPER_TEETH, VocalTract::LOWER_TEETH_ORIGINAL
  };
  for (int k = 0; k < 9; k++)
  {
    Surface *s = &vt->surface[REF[k]];
    S();
    for (int i = 0; i < s->numVertices; i++) { P3(s->vertex[i].coord); }
    E();
  }
  for (int k = VocalTract::LOW_VELUM; k <= VocalTract::HIGH_VELUM; k++)
  {
    Surface *s = &vt->surface[k];
    S();
    for (int i = 0; i < s->numVertices; i++) { P3(s->vertex[i].coord); }
    E();
  }
  {
    Surface *s = &vt->surface[VocalTract::UVULA_ORIGINAL];
    S();
    for (int i = 0; i < s->numVertices; i++) { P3(s->vertex[i].coord); }
    E();
  }
  dumpLineStrip3D(vt->wideLipCornerPath);
  dumpLineStrip3D(vt->narrowLipCornerPath);
  fclose(out);
  return 0;
}

static int limits(int argc, char **argv)
{
  if (argc < 5) { return 2; }
  VocalTract *vt = loadSpeaker(argv[2]);
  In in(argv[3]);
  openOut(argv[4]);
  while (in.more())
  {
    string t = in.s();
    if (t == "E")
    {
      Point2D C, A;
      C.x = in.d(); C.y = in.d();
      double rx = in.d(), ry = in.d();
      A.x = in.d(); A.y = in.d();
      int n = in.n();
      LineStrip2D border;
      for (int i = 0; i < n; i++) { double x = in.d(); double y = in.d(); border.addPoint(Point2D(x, y)); }
      Point2D R = vt->limitEllipsePos(C, rx, ry, border, A);
      S(); P2(R); E();
    }
    else if (t == "T")
    {
      double v = in.d();
      S(); D(vt->tongueSideParamToElevation_cm(v)); D(vt->tongueSideParamToMinArea_cm2(v)); E();
    }
    else if (t == "B")
    {
      double y = in.d();
      S(); D(vt->getPharynxBackX(y)); E();
    }
    else { fprintf(stderr, "bad token %s\n", t.c_str()); return 2; }
  }
  fclose(out);
  return 0;
}

static int exportFiles(int argc, char **argv)
{
  if (argc < 6) { return 2; }
  VocalTract *vt = loadSpeaker(argv[2]);
  int k = atoi(argv[3]);
  vt->setParams(vt->shapes[k].param);
  vt->calculateAll();
  bool ok1 = vt->exportTractContourSvg(string(argv[4]), true, true);
  bool ok2 = vt->exportCrossSections(string(argv[5]));
  printf("R export %d %d\n", ok1 ? 1 : 0, ok2 ? 1 : 0);
  return 0;
}

int main(int argc, char **argv)
{
  if (argc < 2) { fprintf(stderr, "usage: vocal_tract frames|time|xml|xml-mod|read|limits|export ...\n"); return 2; }
  string cmd = argv[1];
  if (cmd == "frames") { return frames(argc, argv, false); }
  if (cmd == "time") { return frames(argc, argv, true); }
  if (cmd == "xml") { return xml(argc, argv); }
  if (cmd == "xml-mod") { return xmlMod(argc, argv); }
  if (cmd == "read") { return readCmd(argc, argv); }
  if (cmd == "limits") { return limits(argc, argv); }
  if (cmd == "export") { return exportFiles(argc, argv); }
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 2;
}
