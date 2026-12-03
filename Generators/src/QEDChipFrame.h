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

// ITS / MFT hits rebuilt in the frame of their chip, as the ITSMFT digitiser reads them (chip, local start / end
// through the 30 um sensitive slab, Edep, time).
//
// The flow models generate ITS / MFT hits in global coordinates, with start-end segments ~25x longer than real (mm
// instead of the 30-50 um through the sensor) and in random directions: in the chip frame they mostly miss the
// sensitive layer and the ALPIDE response fires a pixel for 2-7 % of them (real: 91 %).
//
// Real hits run along the momentum, between the faces of the slab y in [yLo, yHi] (local frame).  With u = p / |p|
// (local), the entry face yIn (yLo if u_y > 0) and the chord C = (yHi - yLo) / |u_y|, a hit starts at depth
// yIn + a (yOut - yIn), ends at yIn + b (yOut - yIn), has path length L = k C (drawn directly for grazing tracks,
// which curl) and runs in the plane along w, the in-plane direction of u, centred on (x, z):
//   type 0 crossing (a = 0, b = 1), 1 same face (a = b = 0), 2 stops inside (a = 0), 3 starts inside (b = 1),
//   4 both inside.  Edep = L r (types 0, 3) or drawn directly (1, 2, 4).
// From the generated hit: chip (QEDChannelFinder), local momentum (|u_y| mapped onto the real incidence per |p| bin);
// type ~ P(type | group, |p| bin, signed |u_y| bin); (a, b, k, L, Edep) from a reservoir of real hits of the same
// (group, type, |p| bin, signed u_y bin), Edep / L of types 0, 3 from that cell's quantiles; mid-plane (x, z) from
// the real per-group distribution.  Time is kept.
//
// Layer shares (optional "layer_accept"): the flows under-produce the rare outer layers (ITS outer barrel -12 to
// -30 %).  A generated hit on layer l is accepted with probability accept[l] = w_l / max w, w_l = real share /
// generated share (generated: all candidates, those with no chip counting as rejected), and the generator draws
// `oversample` = max w candidates per hit (HitFilter in QEDFastGen.cxx).
//
// Companions (optional "chains"): 21 % of real ITS inner-barrel hits (outer barrel 15 %, MFT 4.5 %)
// follow an earlier hit of the same event on the same chip -- looping low-momentum electrons, delta electrons.  The
// writer lets every hit not yet taken lead: m ~ P(m | |p| bin, sign u_y, hits of the event still free).
// With m > 0 the leader and its m companions are a real chain of that cell (the big, low-momentum leaders are the ones
// with companions), in the chip frame as they are (loopers span mm and are oriented by the field), placed at a drawn
// mid-plane point and shifted together to stay on the sensor; the companions take the slots of free hits (weight companionShare(p)).
// Chains are drawn per layer when the tables have such cells (key 100 + layer; layer-0 chains are larger), else pooled.
// "absolute" chains are written where they were on their chip: re-placed and shifted to stay on the sensor, a companion
// mm away from its leader often lands on the inactive sensor edge.  With m = 0
// the hit is rebuilt as above, from tables fitted on the hits alone on their chip.
// With "relocate", a leader that lands on a chip already holding another chip-event of the event is turned to a
// random azimuth (QEDFastGen.cxx): hits of unrelated real tracks share a chip ~3x less often than independent hits
// would (ITS layer 0: 0.004 vs 0.012 per event), and the real chains already hold those.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Math/Point3D.h>
#include <Math/Vector3D.h>
#include <nlohmann/json.hpp>

#include "ITSBase/GeometryTGeo.h"
#include "MFTBase/GeometryTGeo.h"
#include "MathUtils/Cartesian.h"

class QEDChipFrame
{
 public:
  struct Companion {
    std::array<double, 3> start, end, mom; // global, cm / GeV
    double edep, dt;                       // GeV, ns after the leader
  };

  /// tablesFile: chipframe.json of the artefact set; the geometry must be loaded already (QEDChannelFinder::init)
  void init(const std::string& tablesFile)
  {
    std::ifstream in(tablesFile);
    if (!in) {
      throw std::runtime_error("cannot read " + tablesFile);
    }
    auto j = nlohmann::json::parse(in);
    mYLo = j["faces_y_cm"][0];
    mYHi = j["faces_y_cm"][1];
    mXMax = j["sensor_half_xz_cm"][0];
    mZMax = j["sensor_half_xz_cm"][1];
    mPEdges = j["log10p_edges"].get<std::vector<double>>();
    mUyEdges = j["abs_uy_edges"].get<std::vector<double>>();
    mResEdges = j["signed_uy_edges_reservoir"].get<std::vector<double>>();
    mUyAbsL = j["abs_uy_path_drawn_below"];
    for (const auto& [t, cols] : j["columns_by_type"].items()) {
      mCols[std::stoi(t)] = cols.get<std::vector<int>>();
    }
    const char* names[3] = {"ITS_IB", "ITS_OB", "MFT"};
    for (int g = 0; g < 3; ++g) {
      const auto& jg = j["groups"][names[g]];
      auto& G = mGroups[g];
      G.typeProb = jg["type_prob"].get<std::vector<std::vector<std::vector<double>>>>();
      G.xq = jg["x_quantiles"].get<std::vector<double>>();
      G.zq = jg["z_quantiles"].get<std::vector<double>>();
      for (const auto& [k, v] : jg["abs_uy_real"].items()) {
        G.uyReal[std::stoi(k)] = v.get<std::vector<double>>();
      }
      for (const auto& [k, v] : jg["abs_uy_generated"].items()) {
        G.uyGen[std::stoi(k)] = v.get<std::vector<double>>();
      }
      // a string value names another cell with the same rows
      auto table = [](const nlohmann::json& jt, std::map<long, std::vector<float>>& dst) {
        for (const auto& [k, v] : jt.items()) {
          dst[parseKey(k)] = v.is_string() ? jt[v.get<std::string>()].get<std::vector<float>>() : v.get<std::vector<float>>();
        }
      };
      table(jg["reservoir"], G.res);
      table(jg["ratio_quantiles"], G.ratioQ);
    }
    if (j.contains("layer_accept")) {
      for (const auto& [d, v] : j["layer_accept"].items()) {
        const int k = d == "ITS" ? 0 : 1;
        mAccept[k] = v["accept"].get<std::vector<double>>();
        mOversample[k] = v["oversample"];
      }
    }
    if (j.contains("chains")) {
      const auto& jc = j["chains"];
      mChainPEdges = jc["log10p_edges"].get<std::vector<double>>();
      mFreeEdges = jc["free_edges"].get<std::vector<double>>();
      mFreeEdges.push_back(1e9);
      for (int g = 0; g < 3; ++g) {
        const auto& jg = jc["groups"][names[g]];
        auto& G = mGroups[g];
        G.compShare = jg["companion_share"].get<std::vector<double>>();
        G.mProb = jg["m_prob"].get<std::vector<std::vector<std::vector<std::vector<double>>>>>();
        for (const auto& [k, v] : jg["chains"].items()) {
          G.chains[parseKey(k)] = v.get<std::vector<float>>();
        }
      }
      mChains = true;
      mRelocate = jc.value("relocate", false);
      mAbsolute = jc.value("absolute", false);
    }
    auto mask = o2::math_utils::bit2Mask(o2::math_utils::TransformType::L2G);
    o2::its::GeometryTGeo::Instance()->fillMatrixCache(mask);
    o2::mft::GeometryTGeo::Instance()->fillMatrixCache(mask);
    mReady = true;
  }
  bool ready() const { return mReady; }

  /// per-layer acceptance (empty: no correction) and candidates per hit
  const std::vector<double>& layerAccept(bool its) const { return mAccept[its ? 0 : 1]; }
  double layerOversample(bool its) const { return mOversample[its ? 0 : 1]; }
  bool hasChains() const { return mChains; }
  bool relocate() const { return mRelocate; }
  /// probability that a hit of momentum p (GeV) on this chip is a companion of an earlier one
  double companionShare(bool its, int chip, double p) const
  {
    const auto& G = mGroups[its ? (chip < 432 ? 0 : 1) : 2];
    return G.compShare[bin(mChainPEdges, std::log10(std::max(p, 1e-9)))];
  }
  /// ITS layer 0-6, MFT layer 0-9 (2 per disk)
  static int layer(bool its, int chip)
  {
    return its ? o2::its::GeometryTGeo::Instance()->getLayer(chip) : o2::mft::GeometryTGeo::Instance()->getLayer(chip);
  }

  /// replace start / end (global, cm), momentum (global, GeV) and Edep (GeV) of a hit on chip `chip`
  /// with maxComp > 0 (and chains in the tables), also draws up to maxComp companions on the same chip
  void rebuild(bool its, int chip, std::array<double, 3>& start, std::array<double, 3>& end, std::array<double, 3>& mom,
               double& edep, std::mt19937& rng, int maxComp = 0, std::vector<Companion>* comps = nullptr) const
  {
    if (comps) {
      comps->clear();
    }
    const auto& m = its ? o2::its::GeometryTGeo::Instance()->getMatrixL2G(chip) : o2::mft::GeometryTGeo::Instance()->getMatrixL2G(chip);
    const int g = its ? (chip < 432 ? 0 : 1) : 2;
    const auto& G = mGroups[g];
    std::uniform_real_distribution<double> U(0., 1.);

    auto pl = m.ApplyInverse(ROOT::Math::XYZVector(mom[0], mom[1], mom[2]));
    const double p = std::sqrt(pl.Mag2());
    double u[3] = {pl.X() / p, pl.Y() / p, pl.Z() / p};
    if (std::abs(u[1]) < 1e-3) {
      u[1] = std::copysign(1e-3, u[1]);
    }
    const int pb = bin(mPEdges, std::log10(std::max(p, 1e-9)));

    // companions: m ~ P(m | |p| bin, sign u_y, free hits = maxComp); with m > 0 leader and companions are a real chain
    if (mChains && comps && maxComp > 0) {
      const int cb = bin(mChainPEdges, std::log10(std::max(p, 1e-9))), sg = u[1] > 0, fb = bin(mFreeEdges, maxComp);
      const auto& pm = G.mProb[cb][sg][fb];
      double xm = U(rng), cm = 0;
      int nc = int(pm.size()) - 1;
      for (int k = 0; k < int(pm.size()); ++k) {
        if (xm < (cm += pm[k])) {
          nc = k;
          break;
        }
      }
      nc = std::min(nc, maxComp);
      const std::vector<float>* rows = nullptr;
      for (; nc > 0; --nc) {
        for (long kk : {key(cb, sg, nc), key(-1, sg, nc), key(100 + layer(its, chip), -1, nc), key(-1, -1, nc)}) {
          if (auto it = G.chains.find(kk); it != G.chains.end()) {
            rows = &it->second;
            break;
          }
        }
        if (rows) {
          break;
        }
      }
      if (rows) {
        chain(m, G, *rows, nc, start, end, mom, edep, *comps, rng);
        return;
      }
    }

    // incidence map: generated |u_y| -> real, per |p| bin; in-plane direction kept
    const double ay = std::abs(u[1]);
    const auto& gq = G.uyGen.count(pb) && G.uyReal.count(pb) ? G.uyGen.at(pb) : G.uyGen.at(-1);
    const auto& rq = G.uyGen.count(pb) && G.uyReal.count(pb) ? G.uyReal.at(pb) : G.uyReal.at(-1);
    const double ayNew = std::clamp(interp(ay, gq, rq), 1e-3, 1.0);
    const double sc = std::sqrt(1 - ayNew * ayNew) / std::max(std::sqrt(std::max(1 - ay * ay, 0.)), 1e-9);
    u[0] *= sc;
    u[2] *= sc;
    u[1] = std::copysign(ayNew, u[1]);

    // hit type and its shape row
    const int nub = mUyEdges.size() - 1;
    const int ub = bin(mUyEdges, std::abs(u[1])) + (u[1] > 0 ? nub : 0);
    const int rb = bin(mResEdges, u[1]);
    const auto& pr = G.typeProb[pb][ub];
    double x = U(rng), c = 0;
    int type = 4;
    for (int t = 0; t < 5; ++t) {
      if (x < (c += pr[t])) {
        type = t;
        break;
      }
    }
    double row[5] = {0., 1., 1., 0., 0.}; // a, b, k = L / C, L, Edep (types 1, 2, 4)
    const auto& cols = mCols.at(type);
    const long cell = key(type, pb, rb);
    const auto& rs = G.res.at(cell);
    const size_t n = rs.size() / cols.size();
    const size_t i = std::min<size_t>(n - 1, size_t(U(rng) * n));
    for (size_t k = 0; k < cols.size(); ++k) {
      row[cols[k]] = rs[i * cols.size() + k];
    }

    // segment in the local frame
    const double yIn = u[1] > 0 ? mYLo : mYHi, yOut = mYLo + mYHi - yIn;
    const double C = (mYHi - mYLo) / std::abs(u[1]);
    const double len = std::abs(u[1]) < mUyAbsL ? row[3] : row[2] * C;
    const double ys = yIn + row[0] * (yOut - yIn), ye = yIn + row[1] * (yOut - yIn);
    const double D = std::sqrt(std::max(len * len - (ye - ys) * (ye - ys), 0.)); // in-plane extent
    const double wn = std::max(std::hypot(u[0], u[2]), 1e-12), wx = u[0] / wn, wz = u[2] / wn;
    const double qx = quantile(G.xq, U(rng)), qz = quantile(G.zq, U(rng));
    double s[3] = {qx - 0.5 * D * wx, ys, qz - 0.5 * D * wz}, e[3] = {qx + 0.5 * D * wx, ye, qz + 0.5 * D * wz};
    for (int k : {0, 2}) { // keep the segment on the sensor
      const double lim = k == 0 ? mXMax : mZMax;
      const double lo = std::min(s[k], e[k]), hi = std::max(s[k], e[k]);
      const double shift = (hi > lim ? lim - hi : 0.) + (lo < -lim ? -lim - lo : 0.);
      s[k] += shift;
      e[k] += shift;
    }
    const double L = std::sqrt((e[0] - s[0]) * (e[0] - s[0]) + (e[1] - s[1]) * (e[1] - s[1]) + (e[2] - s[2]) * (e[2] - s[2]));
    if (type == 0 || type == 3) { // Edep / L from the cell's quantiles (Landau)
      const auto& rq = G.ratioQ.at(cell);
      edep = L * quantile(rq, U(rng));
    } else {
      edep = row[4];
    }

    auto gs = m(ROOT::Math::XYZPoint(s[0], s[1], s[2]));
    auto ge = m(ROOT::Math::XYZPoint(e[0], e[1], e[2]));
    auto gp = m(ROOT::Math::XYZVector(u[0] * p, u[1] * p, u[2] * p));
    start = {gs.X(), gs.Y(), gs.Z()};
    end = {ge.X(), ge.Y(), ge.Z()};
    mom = {gp.X(), gp.Y(), gp.Z()};
  }

 private:
  struct Group {
    std::vector<std::vector<std::vector<double>>> typeProb; // [|p| bin][signed |u_y| bin][type]
    std::vector<double> xq, zq;
    std::map<int, std::vector<double>> uyReal, uyGen; // |p| bin (-1: all) -> |u_y| quantiles
    std::map<long, std::vector<float>> res, ratioQ; // (type, |p| bin, signed u_y bin) -> rows / Edep / L quantiles
    std::vector<double> compShare;                       // companion share by |p| bin (chain bins)
    std::vector<std::vector<std::vector<std::vector<double>>>> mProb; // [|p| bin][sign u_y][free-hit bin][companions]
    std::map<long, std::vector<float>> chains;           // (|p| bin, sign, m), -1 = pooled -> chains of 11 x m numbers
  };
  static long key(int t, int b, int r) { return (t * 100L + b) * 100L + r; }
  static long parseKey(const std::string& k)
  {
    int t, b, r;
    std::sscanf(k.c_str(), "%d_%d_%d", &t, &b, &r);
    return key(t, b, r);
  }
  static int bin(const std::vector<double>& edges, double v)
  {
    int b = int(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin()) - 1;
    return std::clamp(b, 0, int(edges.size()) - 2);
  }
  static double interp(double v, const std::vector<double>& xs, const std::vector<double>& ys)
  {
    if (v <= xs.front()) {
      return ys.front();
    }
    if (v >= xs.back()) {
      return ys.back();
    }
    size_t i = std::upper_bound(xs.begin(), xs.end(), v) - xs.begin();
    const double dx = xs[i] - xs[i - 1];
    return dx > 0 ? ys[i - 1] + (ys[i] - ys[i - 1]) * (v - xs[i - 1]) / dx : ys[i];
  }

  template <typename T>
  static double quantile(const std::vector<T>& q, double v)
  {
    const double x = v * (q.size() - 1);
    const size_t i = std::min(size_t(x), q.size() - 2);
    return q[i] + (q[i + 1] - q[i]) * (x - i);
  }

  /// leader and nc companions from a real chain of `rows` (offsets from the leader's mid-plane point, chip frame), placed
  /// at a drawn mid-plane point and shifted together to stay on the sensor
  template <typename M>
  void chain(const M& m, const Group& G, const std::vector<float>& rows, int nc, std::array<double, 3>& start,
             std::array<double, 3>& end, std::array<double, 3>& mom, double& edep, std::vector<Companion>& comps,
             std::mt19937& rng) const
  {
    std::uniform_real_distribution<double> U(0., 1.);
    const size_t len = 11 * (nc + 1), nr = rows.size() / len;
    const float* r0 = rows.data() + std::min<size_t>(nr - 1, size_t(U(rng) * nr)) * len;
    // "absolute" chains are where they were on their chip; others are placed at a drawn mid-plane point
    const double qx = mAbsolute ? 0. : quantile(G.xq, U(rng)), qz = mAbsolute ? 0. : quantile(G.zq, U(rng));
    std::vector<std::array<double, 9>> cl(nc + 1); // local start, end, momentum: leader, then companions
    for (int k = 0; k <= nc; ++k) {
      const float* r = r0 + 11 * k;
      cl[k] = {qx + r[0], r[1], qz + r[2], qx + r[3], r[4], qz + r[5], r[6], r[7], r[8]};
    }
    for (int k : {0, 2}) {
      if (mAbsolute) {
        break;
      }
      const double lim = k == 0 ? mXMax : mZMax;
      double lo = 1e9, hi = -1e9;
      for (const auto& c : cl) {
        lo = std::min({lo, c[k], c[3 + k]});
        hi = std::max({hi, c[k], c[3 + k]});
      }
      const double shift = hi - lo > 2 * lim ? -0.5 * (hi + lo) : (hi > lim ? lim - hi : 0.) + (lo < -lim ? -lim - lo : 0.);
      for (auto& c : cl) {
        c[k] += shift;
        c[3 + k] += shift;
      }
    }
    comps.clear();
    for (int k = 0; k <= nc; ++k) {
      const auto& c = cl[k];
      auto gs = m(ROOT::Math::XYZPoint(c[0], c[1], c[2]));
      auto ge = m(ROOT::Math::XYZPoint(c[3], c[4], c[5]));
      auto gp = m(ROOT::Math::XYZVector(c[6], c[7], c[8]));
      if (k == 0) {
        start = {gs.X(), gs.Y(), gs.Z()};
        end = {ge.X(), ge.Y(), ge.Z()};
        mom = {gp.X(), gp.Y(), gp.Z()};
        edep = r0[9];
      } else {
        comps.push_back({{gs.X(), gs.Y(), gs.Z()}, {ge.X(), ge.Y(), ge.Z()}, {gp.X(), gp.Y(), gp.Z()}, r0[11 * k + 9], r0[11 * k + 10]});
      }
    }
  }

  bool mReady = false;
  double mYLo = 0, mYHi = 0, mXMax = 0, mZMax = 0, mUyAbsL = 0;
  std::vector<double> mPEdges, mUyEdges, mResEdges;
  std::map<int, std::vector<int>> mCols;
  std::array<Group, 3> mGroups;
  std::array<std::vector<double>, 2> mAccept;
  std::array<double, 2> mOversample{1., 1.};
  bool mChains = false, mRelocate = false, mAbsolute = false;
  std::vector<double> mChainPEdges, mFreeEdges;
};
