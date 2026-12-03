// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

// Detector channel / chip ID of a generated hit, from its position and the ALICE geometry.
//
// The full simulation takes the ID from the Geant volume the hit is in (copy numbers of the
// sensitive volume and its mothers, see each detector's Detector.cxx / Geometry.cxx); all
// digitisers select the channel from it.  The fast generator has no volumes, so the volume at the
// hit position is looked up in the geometry -- which must be the one the digitisers use (the run's
// aligned geometry).  Reproduces the IDs of real Geant hits: FV0 99.995 %, FT0 / FDD / ITS / MFT 100 %.
//
//   FV0  cell = sector + 4 * half + 8 * ring   (cell copy = ring; mothers: sector, half); midpoint of start-end
//   FT0  channel = Sim2DataChannels[4 * module + quadrant - 1]  (0REG photocathode quadrant in 0MOD)
//   FDD  channel = 4 * (layer + detector copy - 1) + sector - 1,  layer 0 = FDC, 2 = FDA
//   ITS  GeometryTGeo::getChipIndex(layer, halfbarrel, stave, halfstave, module, chip); end point
//   MFT  GeometryTGeo::getSensorIndex(half, disk, ladder, sensor); end point
//   (real ITS / MFT segments are ~40 um, but the generated start is drawn independently of the end
//   and can lie cm away: the midpoint then falls between ITS layers.  The end is sharp in r.)
//
// Generated positions are approximate: a hit outside every sensitive volume (e.g. in a gap between
// cells) takes the nearest one within 2 cm (ITS 1 cm).  -1: nothing found.
//
// Speed: FT0, ITS and MFT sensitive volumes are boxes (photocathode quadrants, 30 um sensors).  They
// are collected once with their global matrices, and a hit is tested against the boxes near it (1 cm
// spatial index), < 1 us per hit.  FV0 cells (80 composite shapes) are collected the same way and a
// hit is tested with Contains() against the cells whose bounding box holds it (~1 us per hit;
// navigating the full geometry costs ~35 us per point); a hit in a gap takes the nearest cell on rings
// around it.  FDD (few hits) uses navigation, cached on a lazy 2 mm x-y grid per z slice -- a grid
// cell whose centre and 4 corners give the same channel answers from the cache; in a cell crossing a
// boundary the hit is looked up directly, and only if that fails (hit in a gap) it takes the nearest
// channel of the cell centre.
#pragma once

#include <TGeoManager.h>
#include <TGeoNode.h>
#include <TGeoBBox.h>
#include <TGeoMatrix.h>
#include <TGeoVolume.h>

#include "ITSBase/GeometryTGeo.h"
#include "MFTBase/GeometryTGeo.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <limits>
#include <vector>

class QEDChannelFinder
{
 public:
  /// geomFile: an (aligned) o2sim geometry file; ft0Lut: FT0 Sim2DataChannels.txt
  void init(const std::string& geomFile, const std::string& ft0Lut)
  {
    if (!TGeoManager::Import(geomFile.c_str())) {
      throw std::runtime_error("cannot read geometry " + geomFile);
    }
    initFromGeoManager(ft0Lut);
  }
  /// use the geometry already in gGeoManager (e.g. the aligned geometry a digitiser has loaded)
  void initFromGeoManager(const std::string& ft0Lut)
  {
    if (!gGeoManager) {
      throw std::runtime_error("no geometry loaded (gGeoManager is null)");
    }
    if (!o2::its::GeometryTGeo::Instance()->isBuilt()) {
      o2::its::GeometryTGeo::Instance()->Build(0);
    }
    if (!o2::mft::GeometryTGeo::Instance()->isBuilt()) {
      o2::mft::GeometryTGeo::Instance()->Build(0);
    }
    std::ifstream in(ft0Lut);
    int v;
    while (in >> v) {
      mFT0Lut.push_back(v);
    }
    if (mFT0Lut.empty()) {
      throw std::runtime_error("cannot read FT0 channel table " + ft0Lut);
    }
    buildBoxes();
    mReady = true;
  }
  bool ready() const { return mReady; }

  int fv0(double xs, double ys, double zs, double xe, double ye, double ze) const
  {
    // cell of the track segment: its midpoint (end points sit on the cell faces)
    double x = 0.5 * (xs + xe), y = 0.5 * (ys + ye), z = 0.5 * (zs + ze);
    return spiral(x, y, z, [this](double x, double y, double z) { return fv0At(x, y, z); });
  }

  int ft0(double x, double y, double z) const { return mFT0Boxes.find(x, y, z); }

  int fdd(double x, double y, double z) const
  {
    return cached(2, x, y, z, 0.5, [this](double x, double y, double z) { return spiral(x, y, z, [this](double x, double y, double z) { return fddAt(x, y, z); }); },
                  [this](double x, double y, double z) { return fddAt(x, y, z); });
  }

  int its(double xs, double ys, double zs, double xe, double ye, double ze) const
  {
    return mITSBoxes.find(xe, ye, ze);
  }
  int mft(double xs, double ys, double zs, double xe, double ye, double ze) const
  {
    return mMFTBoxes.find(xe, ye, ze);
  }

 private:
  /// boxes (global matrix + half sizes) with their detector ID, and a 1 cm grid of the boxes within
  /// maxDist of each cell
  class BoxSet
  {
   public:
    void add(const TGeoHMatrix& m, const TGeoBBox* b, int id)
    {
      Box x;
      const double* r = m.GetRotationMatrix();
      const double* t = m.GetTranslation();
      for (int i = 0; i < 9; i++) {
        x.r[i] = r[i];
      }
      for (int i = 0; i < 3; i++) {
        x.t[i] = t[i] + r[3 * i] * b->GetOrigin()[0] + r[3 * i + 1] * b->GetOrigin()[1] + r[3 * i + 2] * b->GetOrigin()[2];
      }
      x.h[0] = b->GetDX();
      x.h[1] = b->GetDY();
      x.h[2] = b->GetDZ();
      x.id = id;
      mBoxes.push_back(x);
    }
    void build(double maxDist)
    {
      mMax = maxDist;
      for (int k = 0; k < (int)mBoxes.size(); k++) {
        const Box& b = mBoxes[k];
        double lo[3], hi[3];
        for (int i = 0; i < 3; i++) { // global AABB of the box, widened by maxDist
          double e = std::fabs(b.r[3 * i]) * b.h[0] + std::fabs(b.r[3 * i + 1]) * b.h[1] + std::fabs(b.r[3 * i + 2]) * b.h[2] + maxDist;
          lo[i] = b.t[i] - e;
          hi[i] = b.t[i] + e;
        }
        for (long ix = cell(lo[0]); ix <= cell(hi[0]); ix++) {
          for (long iy = cell(lo[1]); iy <= cell(hi[1]); iy++) {
            for (long iz = cell(lo[2]); iz <= cell(hi[2]); iz++) {
              mGrid[key(ix, iy, iz)].push_back(k);
            }
          }
        }
      }
    }
    int size() const { return mBoxes.size(); }
    /// ID of the box containing (x, y, z), else of the nearest one within maxDist, else -1
    int find(double x, double y, double z) const
    {
      auto it = mGrid.find(key(cell(x), cell(y), cell(z)));
      if (it == mGrid.end()) {
        return -1;
      }
      int best = -1;
      double bestD = mMax * mMax;
      for (int k : it->second) {
        const Box& b = mBoxes[k];
        double p[3] = {x - b.t[0], y - b.t[1], z - b.t[2]}, d2 = 0;
        for (int j = 0; j < 3; j++) {
          double l = b.r[j] * p[0] + b.r[3 + j] * p[1] + b.r[6 + j] * p[2]; // local = R^T (p - t)
          double e = std::fabs(l) - b.h[j];
          d2 += e > 0 ? e * e : 0;
        }
        if (d2 == 0) {
          return b.id;
        }
        if (d2 < bestD) {
          bestD = d2;
          best = b.id;
        }
      }
      return best;
    }

   private:
    struct Box {
      double r[9], t[3], h[3];
      int id;
    };
    static long cell(double v) { return std::lround(std::floor(v)); } // 1 cm cells
    static uint64_t key(long ix, long iy, long iz)
    {
      return (uint64_t(ix + 1048576) & 0x1FFFFF) << 42 | (uint64_t(iy + 1048576) & 0x1FFFFF) << 21 | (uint64_t(iz + 1048576) & 0x1FFFFF);
    }
    std::vector<Box> mBoxes;
    std::unordered_map<uint64_t, std::vector<int>> mGrid;
    double mMax = 0;
  };

  /// FV0 cells: global matrix, shape and global bounding box
  struct ShapeCell {
    TGeoHMatrix m;
    const TGeoShape* shape;
    double lo[3], hi[3];
    int id;
  };
  std::vector<ShapeCell> mFV0Cells;
  void addFV0Cell(const TGeoHMatrix& m, const TGeoShape* s, int id)
  {
    ShapeCell c{m, s, {}, {}, id};
    auto* b = static_cast<const TGeoBBox*>(s); // every TGeoShape is a TGeoBBox (its bounding box)
    const double* r = m.GetRotationMatrix();
    double o[3];
    m.LocalToMaster(b->GetOrigin(), o);
    const double h[3] = {b->GetDX(), b->GetDY(), b->GetDZ()};
    for (int i = 0; i < 3; i++) {
      double e = std::fabs(r[3 * i]) * h[0] + std::fabs(r[3 * i + 1]) * h[1] + std::fabs(r[3 * i + 2]) * h[2];
      c.lo[i] = o[i] - e;
      c.hi[i] = o[i] + e;
    }
    mFV0Cells.push_back(c);
  }

  /// collect the FT0 / ITS / MFT sensitive boxes and the FV0 cells; IDs from the copy numbers as in the full simulation
  void buildBoxes()
  {
    TGeoIterator it(gGeoManager->GetTopVolume());
    TGeoNode* node;
    while ((node = it())) {
      const char* n = node->GetVolume()->GetName();
      if (startsWith(node->GetName(), "FV0SCINTCELL") || startsWith(node->GetName(), "FV0PLASTCELL")) {
        int lev = it.GetLevel();
        auto cp = [&](int k) { return lev - k >= 1 ? it.GetNode(lev - k)->GetNumber() : -1; };
        addFV0Cell(TGeoHMatrix(*it.GetCurrentMatrix()), node->GetVolume()->GetShape(), cp(1) + 4 * cp(2) + 8 * cp(0));
        continue;
      }
      bool ft0 = startsWith(n, "0REG"), its = startsWith(n, "ITSUSensor"), mft = startsWith(n, "MFTSensor");
      if (!ft0 && !its && !mft) {
        continue;
      }
      int lev = it.GetLevel();
      auto cp = [&](int k) { return lev - k >= 1 ? it.GetNode(lev - k)->GetNumber() : -1; };
      TGeoHMatrix m(*it.GetCurrentMatrix());
      auto* box = dynamic_cast<TGeoBBox*>(node->GetVolume()->GetShape());
      if (!box) {
        continue;
      }
      if (ft0) {
        int idx = 4 * cp(1) + cp(0) - 1;
        if (idx >= 0 && idx < (int)mFT0Lut.size()) {
          mFT0Boxes.add(m, box, mFT0Lut[idx]);
        }
      } else if (its) {
        mITSBoxes.add(m, box, o2::its::GeometryTGeo::Instance()->getChipIndex(std::atoi(n + 10), cp(5), cp(4), cp(3), cp(2), cp(1)));
      } else {
        mMFTBoxes.add(m, box, o2::mft::GeometryTGeo::Instance()->getSensorIndex(cp(4), cp(3), cp(2), cp(1)));
      }
    }
    mFT0Boxes.build(2.0);
    mITSBoxes.build(1.0);
    mMFTBoxes.build(2.0);
  }
  BoxSet mFT0Boxes, mITSBoxes, mMFTBoxes;

 public:
  int nBoxes(int d) const { return d == 0 ? mFT0Boxes.size() : d == 1 ? mITSBoxes.size() : mMFTBoxes.size(); }

 private:
  static constexpr double kRings[] = {0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0};
  static constexpr double kCell = 0.2; // cm, x-y cache grid

  /// first ID found by f on rings of growing radius around (x, y)
  template <typename F>
  static int spiral(double x, double y, double z, F f)
  {
    for (double r : kRings) {
      for (int k = 0; k < (r > 0 ? 8 : 1); k++) {
        int c = f(x + r * std::cos(k * M_PI / 4), y + r * std::sin(k * M_PI / 4), z);
        if (c >= 0) {
          return c;
        }
      }
    }
    return -1;
  }

  /// cached lookup on the x-y grid of detector det, z slices of width zStep (see the header comment)
  template <typename Full, typename Direct>
  int cached(int det, double x, double y, double z, double zStep, Full full, Direct direct) const
  {
    long ix = std::lround(std::floor(x / kCell)), iy = std::lround(std::floor(y / kCell)), iz = std::lround(z / zStep);
    uint64_t key = (uint64_t(det) << 60) | (uint64_t(iz + 32768) & 0xFFFF) << 40 | (uint64_t(ix + 524288) & 0xFFFFF) << 20 |
                   (uint64_t(iy + 524288) & 0xFFFFF);
    auto it = mCache.find(key);
    if (it == mCache.end()) {
      double x0 = ix * kCell, y0 = iy * kCell, zc = iz * zStep;
      int c = full(x0 + 0.5 * kCell, y0 + 0.5 * kCell, zc);
      bool uniform = c >= 0;
      for (int k = 0; k < 4 && uniform; k++) {
        uniform = full(x0 + (k & 1) * kCell, y0 + (k >> 1) * kCell, zc) == c;
      }
      it = mCache.emplace(key, Cell{uniform, c}).first;
    }
    if (it->second.uniform) {
      return it->second.id;
    }
    int c = direct(x, y, z);
    return c >= 0 ? c : it->second.id;
  }
  struct Cell {
    bool uniform;
    int id;
  };
  mutable std::unordered_map<uint64_t, Cell> mCache;

  int fddAt(double x, double y, double z) const
  {
    double s = z > 0 ? 1 : -1;
    for (double d : {0.001, -0.001, 0.01, -0.01, 0.05, -0.05, 0.2, -0.2, 0.5, -0.5, 1.0, -1.0}) {
      gGeoManager->FindNode(x, y, z + s * d);
      const char* n = gGeoManager->GetCurrentNode()->GetName();
      bool c = startsWith(n, "FDCpad"), a = startsWith(n, "FDApad");
      if (a || c) {
        return ((c ? 0 : 2) + copy(2) - 1) * 4 + copy(1) - 1;
      }
    }
    return -1;
  }

  static bool startsWith(const char* s, const char* p) { return std::string(s).rfind(p, 0) == 0; }
  static int copy(int k)
  {
    auto* n = gGeoManager->GetMother(k);
    return n ? n->GetNumber() : -1;
  }
  int fv0At(double x, double y, double z0) const
  {
    for (double z : {z0, z0 - 0.5, z0 + 0.5, z0 - 1.0, z0 + 1.0, z0 - 1.5, z0 + 1.5}) {
      const double g[3] = {x, y, z};
      for (const auto& c : mFV0Cells) {
        if (g[0] < c.lo[0] || g[0] > c.hi[0] || g[1] < c.lo[1] || g[1] > c.hi[1] || g[2] < c.lo[2] || g[2] > c.hi[2]) {
          continue;
        }
        double l[3];
        c.m.MasterToLocal(g, l);
        if (c.shape->Contains(l)) {
          return c.id;
        }
      }
    }
    return -1;
  }

  std::vector<int> mFT0Lut;
  bool mReady = false;
};
