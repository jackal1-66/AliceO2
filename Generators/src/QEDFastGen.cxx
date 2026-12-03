// Copyright 2024-2025 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \author M+Giacalone - April 2026
/// \brief Standalone generator for QED processes using a fast simulation approach based on ONNX models.

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>
#include <nlohmann/json.hpp>

// ROOT
#include <TFile.h>
#include <TGrid.h>
#include <TTree.h>
#include <TVector3.h>
#include "TSystem.h"

// CCDB
#include "CCDB/CcdbApi.h"
#include "CCDB/CCDBTimeStampUtils.h"

// AliceO2 hit types
#include "DataFormatsFDD/Hit.h"
#include "DataFormatsFT0/HitType.h"
#include "DataFormatsFV0/Hit.h"
#include "ITSMFTSimulation/Hit.h"
#include "QEDChannelFinder.h"
#include "QEDChipFrame.h"

// AliceO2 naming conventions
#include "DetectorsCommonDataFormats/DetectorNameConf.h"
#include "CommonUtils/NameConf.h"
#include "MathUtils/Cartesian.h"  // o2::math_utils::Point3D / Vector3D

#include <algorithm>
#include <unordered_map>
#include <array>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <thread>
#include <utility>
#include <boost/program_options.hpp>

using json = nlohmann::json;

// -- QuantileTransformer (inverse only)
struct QuantileScaler {
  std::vector<float> references;                     // size Q, sorted ascending
  std::vector<std::vector<float>> quantiles_by_feat; // [n_feat][Q]
  int n_features{};
  bool uniform{}; // references == linspace(0, 1, Q) (sklearn): direct index instead of a binary search

  static float interp(const std::vector<float>& xs,
                      const std::vector<float>& ys, float z)
  {
    const int n = static_cast<int>(xs.size());
    if (z <= xs[0])     return ys[0];
    if (z >= xs[n - 1]) return ys[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const int mid = (lo + hi) / 2;
      (xs[mid] <= z ? lo : hi) = mid;
    }
    const float t = (z - xs[lo]) / (xs[hi] - xs[lo]);
    return ys[lo] + t * (ys[hi] - ys[lo]);
  }

  void inverse(std::vector<float>& row) const
  {
    // Apply the inverse transformation using the quantiles and references.
    // std::erff is the error function and estimates the probability that a measurement with a normal distribution (subject to errors) is within
    // standard deviations of the mean
    constexpr float INV_SQRT2 = 1. / std::sqrt(2.f);
    for (int i = 0; i < n_features; ++i) {
      const float u = 0.5f * (1.f + std::erff(row[i] * INV_SQRT2));
      if (uniform) {
        const auto& ys = quantiles_by_feat[i];
        const int n = static_cast<int>(ys.size());
        const float x = std::min(std::max(u, 0.f), 1.f) * (n - 1);
        const int lo = std::min(static_cast<int>(x), n - 2);
        row[i] = ys[lo] + (x - lo) * (ys[lo + 1] - ys[lo]);
      } else {
        row[i] = interp(references, quantiles_by_feat[i], u);
      }
    }
  }
};

// -- Hit-count PMF
struct HitPmf {
  std::vector<int> vals;
  std::vector<double> probs;
};

// -- ONNX Runtime session wrapper
struct OrtSession {
  std::unique_ptr<Ort::Session> session;
  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<std::string> input_names_str;
  std::vector<std::string> output_names_str;
  std::vector<const char*> input_names;
  std::vector<const char*> output_names;
};

// -- Per-side generation (optional side_tables.json)
// A detector with hits on two sides of the IP (FDD: A at z > 0, C at z < 0) whose events are
// one-sided: the side is drawn once per event from P(A | pattern, n_hits), passed to the flow as
// one extra ctx column (1 = A, 0 = C), and every hit is inverse-scaled with that side's own
// quantile table, so it cannot land on the other side.
struct SideTable {
  int n_max{};
  std::map<std::string, std::vector<double>> by_pattern; // pattern key -> P(A | n = 1..n_max)
  std::vector<double> def;                               // fallback for patterns not in the table
  QuantileScaler scaler_A, scaler_C;
  double p_A(const std::string& pkey, int n) const
  {
    auto it = by_pattern.find(pkey);
    const auto& row = (it != by_pattern.end()) ? it->second : def;
    return row[std::min(n, n_max) - 1];
  }
};

// -- FT0 per-channel clusters (optional ft0_clusters.json)
// A real QED FT0 event is a coherent burst of photo-electrons (= hits, for the digitiser) in one channel, the leader
// (~90 % of the hits), plus "satellites" in the neighbouring channels (1.8 cm, 40 ps away).  The flow generates the
// leader: mean position, mean time and logNpe = ln(n + U - 1/2); it is written as n = floor(exp(logNpe) + 1/2) hits at
// its position (the channel is looked up once).  Its satellites are a real satellite set drawn from the library cell of
// the leader's channel and n bin (fallback: channel only): channel, position, time - leader time, n per satellite.
// Every hit is at its cluster's time + a residual drawn from the table of the cluster's n bin.
struct Ft0Clusters {
  bool on{};
  std::vector<int> n_edges;             // n bins of the residual table
  std::vector<std::vector<float>> dt_q; // per bin: equally spaced quantiles of hit time - cluster mean time, ns
  static constexpr int kMaxHits = 5000; // per cluster (real maximum ~ 1 500)
  int n_hits(float logNpe) const { return std::clamp(static_cast<int>(std::floor(std::exp(logNpe) + 0.5f)), 1, kMaxHits); }
  std::vector<int> lead_n_edges;                                      // satellite library bins in the leader n
  std::unordered_map<int, std::vector<std::vector<float>>> sat_sets; // key(channel, bin); set = [m, (ch, x, y, z, dt, n) x m]
  static int sat_key(int ch, int bin) { return ch * 64 + bin + 1; }   // bin -1: channel only
  /// a satellite set for a leader in channel ch with n hits; nullptr: none
  const std::vector<float>* satellites(int ch, int n, double u) const
  {
    int b = 0;
    while (b + 2 < static_cast<int>(lead_n_edges.size()) && n >= lead_n_edges[b + 1])
      ++b;
    for (int k : {sat_key(ch, b), sat_key(ch, -1)}) {
      auto it = sat_sets.find(k);
      if (it != sat_sets.end() && !it->second.empty())
        return &it->second[std::min(static_cast<size_t>(u * it->second.size()), it->second.size() - 1)];
    }
    return nullptr;
  }
  float dt(int n, double u) const
  {
    int b = 0;
    while (b + 2 < static_cast<int>(n_edges.size()) && n >= n_edges[b + 1])
      ++b;
    const auto& q = dt_q[b];
    const double x = u * (q.size() - 1);
    const int lo = std::min(static_cast<int>(x), static_cast<int>(q.size()) - 2);
    return q[lo] + static_cast<float>(x - lo) * (q[lo + 1] - q[lo]);
  }
};

// -- FV0 leader + satellites (optional fv0_satellites.json; prep_fv0_sat.py)
// FV0 hits with Edep > 0 come in showers (2.4 per event, a third of the hit cells with >= 2 hits).  The flow generates
// the leader of each event (its highest-Edep hit); the other hits are a real satellite set drawn from the library cell
// of the leader's cell, the event group (FT0 fired + 2 * ITS fired) and the leader's bins in two of its features (Edep,
// time; fallbacks: any time bin, any Edep bin, any group): cell, position, time - leader time (ns), Edep per satellite.
struct Fv0Satellites {
  bool on{};
  std::array<int, 2> lead_bin_feature{};                             // full-layout index of the two binned leader features
  std::array<std::vector<double>, 2> lead_bin_edges;
  std::unordered_map<int, std::vector<std::vector<float>>> sets;     // set = [m, leader x y z, (cell, x, y, z, dt, Edep) x m]
  static int key(int cell, int group, int b0, int b1) { return ((cell * 8 + group + 1) * 8 + b0 + 1) * 8 + b1 + 1; } // -1: any
  const std::vector<float>* draw(int cell, int group, const std::vector<float>& f, double u) const
  {
    int b[2] = {0, 0};
    for (int i = 0; i < 2; ++i)
      while (b[i] + 2 < static_cast<int>(lead_bin_edges[i].size()) && f[lead_bin_feature[i]] >= lead_bin_edges[i][b[i] + 1])
        ++b[i];
    for (int k : {key(cell, group, b[0], b[1]), key(cell, group, b[0], -1), key(cell, group, -1, -1), key(cell, -1, -1, -1)}) {
      auto it = sets.find(k);
      if (it != sets.end() && !it->second.empty())
        return &it->second[std::min(static_cast<size_t>(u * it->second.size()), it->second.size() - 1)];
    }
    return nullptr;
  }
  /// the satellites of leader f (full FV0 layout) in channel id, appended as full-layout rows with their cells.  A
  /// satellite is placed at f + its offset from the real leader when cellAt (x, y, z -> cell, -1: none) gives its cell
  /// there (FV0 cells are up to ~30 cm wide: a shower stays a shower), else at its absolute position.
  template <typename Rng, typename CellAt>
  void expand(const std::vector<float>& f, int id, int group, Rng& rng, CellAt cellAt,
              std::vector<std::pair<int, std::vector<float>>>& out) const
  {
    const auto* s = draw(id, group, f, std::uniform_real_distribution<double>(0., 1.)(rng));
    for (int k = 0; s && k < static_cast<int>((*s)[0]); ++k) {
      const float* L = s->data() + 1;
      const float* r = s->data() + 4 + 6 * k;
      float p[3] = {f[0] + r[1] - L[0], f[1] + r[2] - L[1], f[2] + r[3] - L[2]};
      if (cellAt(p[0], p[1], p[2]) != static_cast<int>(r[0]))
        p[0] = r[1], p[1] = r[2], p[2] = r[3];
      std::vector<float> h(f.size(), 0.f);
      h[0] = h[8] = p[0], h[1] = h[9] = p[1], h[2] = h[10] = p[2]; // end = start (not generated)
      h[3] = f[3] + r[4];
      h[4] = r[5];
      out.emplace_back(static_cast<int>(r[0]), std::move(h));
    }
  }
};

// -- All artefacts retrieved from disk
struct Artefacts {
  std::vector<std::string> detectors;     // full ordered list from model_cfg.json (defines the context-vector layout)
  std::vector<std::string> sim_detectors; // subset selected via --detectors: only these are simulated and written
  int n_ctx{};
  int cfm_steps{};                   // integration steps read from model_cfg.json
  std::string cfm_method{"euler"};   // ODE solver: "euler" or "midpoint" (model_cfg.json)
  std::map<std::string, int> n_features;
  std::map<std::string, OrtSession> sessions;
  std::map<std::string, QuantileScaler> scalers;
  std::map<std::string, std::vector<std::string>> features;
  // CDF: maps each detector name to a map from pattern string (e.g. "DET1,DET2,...") to HitPmf
  std::map<std::string, std::map<std::string, HitPmf>> cdfs;
  std::vector<std::vector<std::string>> patterns;
  std::vector<double> probs;
  std::map<std::string, SideTable> sides; // optional per-side generation (side_tables.json)
  Ft0Clusters ft0_clusters;               // optional FT0 per-channel clusters (ft0_clusters.json)
  Fv0Satellites fv0_satellites;           // optional FV0 leader + satellites (fv0_satellites.json)
};

// -- Helpers

// Simply makes a comma-separated string from a list of detectors, sorted alphabetically.
static std::string make_key(std::vector<std::string> active)
{
  std::sort(active.begin(), active.end());
  std::string key;
  for (size_t i = 0; i < active.size(); ++i) {
    if (i)
      key += ',';
    key += active[i];
  }
  return key;
}

// Checks if the pattern contains a given detector
static bool key_has(const std::string& key, const std::string& det)
{
  size_t pos = 0;
  while (pos < key.size()) {
    size_t comma = key.find(',', pos);
    std::string tok = (comma == std::string::npos) ? key.substr(pos) : key.substr(pos, comma - pos);
    if (tok == det)
      return true;
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return false;
}

// Detector-group aliases usable in --detectors
// "ALICE2" covers all the currently enabled detectors (Run 3).  
static const std::map<std::string, std::vector<std::string>> detector_groups = {
  {"ALICE2", {"FDD", "FT0", "FV0", "ITS", "MFT"}},
};

// "all" (or an empty string) applies no restriction to the subdetectors.
static std::vector<std::string> parse_detector_list(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(), ::toupper);
  if (s.empty() || s == "ALL")
    return {};
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t comma = s.find(',', pos);
    std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (!tok.empty()) {
      auto grp = detector_groups.find(tok);
      if (grp != detector_groups.end()) {
        for (const auto& det : grp->second)
          if (std::find(out.begin(), out.end(), det) == out.end())
            out.push_back(det);
      } else if (std::find(out.begin(), out.end(), tok) == out.end()) {
        out.push_back(tok);
      }
    }
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return out;
}

// Upper bound on the number of hit rows handed to ONNX Runtime in one Run(),
// to keep memory usage limited and avoid spinning idle threads in the per-session intra-op pools
static constexpr int kOrtBatchRows = 1024;

// NOTE: this cannot use ONNX Runtime's global thread pools. Currently the ORT
// environment is a process-wide singleton and libO2Generators.so already
// constructs one before main() (`global_env` in TPCLoopers.cxx).
// The per-session pools are kept and made harmless in load_artefacts() instead.
// To-do: make global_env a function-local static behind an accessor
static Ort::Env& ort_env()
{
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "qedFastSim");
  return env;
}

// Directory where downloaded ONNX models are stored. When the production CCDB
// local cache is available (ALICEO2_CCDB_LOCALCACHE) the models go once into 
// <cache>/QEDFastGen/
static std::string onnx_cache_dir()
{
  const char* cache = std::getenv("ALICEO2_CCDB_LOCALCACHE");
  if (cache && *cache) {
    std::string dir = std::string(cache) + "/QEDFastGen/";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (!ec)
      return dir;
    LOG(warn) << "Cannot create " << dir << " (" << ec.message() << "), ONNX models will go to ./";
  }
  return "./";
}

// -- Download ONNX models listed in models_onnx.json
// The JSON maps detector names to their source paths, e.g.:
//   { "FDD": "alien://path/to/cfm_FDD.onnx", "FT0": "ccdb://Users/.../cfm_FT0", ... }
// Each model is downloaded into <onnx_dir>/cfm_<DET>.onnx, where load_artefacts()
// finds it unless <dir> ships its own cfm_<DET>.onnx. Local paths are ignored (nothing to
// download). Only the detectors in `selected` are fetched (empty = all).
// Models already present in onnx_dir are reused.  Downloading is meant to run
// as a dedicated single step (--download-models) before any parallel
// simulation tasks start.
static void download_models(const std::string& dir, const std::vector<std::string>& selected,
                            const std::string& onnx_dir)
{
  const std::string json_path = dir + "models_onnx.json";
  std::ifstream f(json_path);
  if (!f) {
    // No models_onnx.json present: assume all .onnx files are already local.
    return;
  }
  const json j = json::parse(f);

  struct Entry { std::string det; std::string src; std::string local; };
  std::vector<Entry> alien_entries, ccdb_entries;

  for (const auto& [det, val] : j.items()) {
    if (!selected.empty() &&
        std::find(selected.begin(), selected.end(), det) == selected.end())
      continue; // detector not selected: skip download
    const std::string src = val.get<std::string>();
    const std::string local = onnx_dir + "cfm_" + det + ".onnx";
    std::error_code ec;
    if (std::filesystem::exists(local, ec) && std::filesystem::file_size(local, ec) > 0) {
      LOG(info) << "  [cache] " << local << " already present, skipping download\n";
      continue;
    }
    if (src.starts_with("alien://"))
      alien_entries.push_back({det, src, local});
    else if (src.starts_with("ccdb://"))
      ccdb_entries.push_back({det, src, local});
    // else: already a local path, nothing to download
  }

  if (alien_entries.empty() && ccdb_entries.empty())
    return;

  LOG(info) << "Downloading ONNX models to " << onnx_dir << " ...\n";

  // interrupted downloads leave only a .part file, never a truncated final file
  const std::string tmp_suffix = ".part";
  auto commit = [](const std::string& tmp, const std::string& local) {
    std::error_code ec;
    std::filesystem::rename(tmp, local, ec);
    if (ec) {
      LOG(fatal) << "Error: Cannot move " << tmp << " to " << local << ": " << ec.message();
      exit(1);
    }
  };

  // Alien downloads via TGrid
  if (!alien_entries.empty()) {
    if (!gGrid) {
      TGrid::Connect("alien://");
      if (!gGrid) {
        LOG(fatal) << "AliEn connection failed, check token.";
        exit(1);
      }
    }
    for (const auto& e : alien_entries) {
      LOG(info) << "  [alien] " << e.src << " -> " << e.local << "\n";
      const std::string tmp = e.local + tmp_suffix;
      if (!TFile::Cp(e.src.c_str(), tmp.c_str())) {
        LOG(fatal) << "Error: Model file " << e.src << " does not exist or failed to copy!";
        exit(1);
      }
      commit(tmp, e.local);
    }
  }

  // CCDB downloads via CcdbApi
  if (!ccdb_entries.empty()) {
    o2::ccdb::CcdbApi api;
    api.init("http://alice-ccdb.cern.ch");
    const long ts = o2::ccdb::getCurrentTimestamp();
    std::map<std::string, std::string> filter;
    for (const auto& e : ccdb_entries) {
      auto ccdb_path = e.src.substr(7); // strip "ccdb://"
      // CCDB uses folder paths; strip .onnx filename if it was included
      if (ccdb_path.find(".onnx") != std::string::npos)
        ccdb_path = ccdb_path.substr(0, ccdb_path.find_last_of('/'));
      LOG(info) << "  [ccdb]  " << ccdb_path << " -> " << e.local << "\n";
      const std::string tmp_fname = "cfm_" + e.det + ".onnx" + tmp_suffix;
      if (!api.retrieveBlob(ccdb_path, onnx_dir, filter, ts, false, tmp_fname.c_str())) {
        LOG(fatal) << "Error: Failed to retrieve " << ccdb_path << " from CCDB!";
        exit(1);
      }
      commit(onnx_dir + tmp_fname, e.local);
    }
  }
}

// -- Load artefacts
// `selected` restricts the simulated detectors (empty = all detectors in
// model_cfg.json).
static Artefacts load_artefacts(const std::string& dir, int n_threads,
                                const std::vector<std::string>& selected,
                                const std::string& onnx_dir)
{
  Artefacts art;

  auto open_json = [&](const std::string& name) -> json {
    std::ifstream f(dir + name);
    if (!f) {
      LOG(fatal) << "Error: Cannot open " << dir << name;
      exit(1);
    }  
    return json::parse(f);
  };
  // Using limited scopes for each file to ensure ifstream objects are closed after reading
  // model_cfg.json
  {
    auto j = open_json("model_cfg.json");
    art.detectors = j["fileNames"].get<std::vector<std::string>>();
    art.n_ctx = j["N_CTX"].get<int>();
    for (const auto& det : art.detectors)
      art.n_features[det] = j["n_features"][det].get<int>();
    // Configs written before 2026-07 carry no CFM_METHOD key -> default "euler".
    art.cfm_steps = j.value("CFM_STEPS", 10);
    art.cfm_method = j.value("CFM_METHOD", std::string("euler"));
    if (art.cfm_method != "euler" && art.cfm_method != "midpoint") {
      LOG(fatal) << "Unknown sampler method in model_cfg.json: " << art.cfm_method;
      exit(1);
    }
    if (selected.empty()) {
      art.sim_detectors = art.detectors;
    } else {
      for (const auto& det : selected)
        if (std::find(art.detectors.begin(), art.detectors.end(), det) == art.detectors.end()) {
          std::string avail;
          for (const auto& d : art.detectors)
            avail += d + " ";
          LOG(error) << "Unknown detector '" << det << "' in --detectors (available: " << avail << ")";
          exit(1);
        }
      // keep config order so loops stay deterministic
      for (const auto& det : art.detectors)
        if (std::find(selected.begin(), selected.end(), det) != selected.end())
          art.sim_detectors.push_back(det);
    }
  }

  // QuantileTransformer table. JSON layout: quantiles[q_idx][feat_idx] transposed to
  // quantiles_by_feat[feat_idx][q_idx]
  auto parse_scaler = [](const json& v) {
    QuantileScaler sc;
    sc.references = v["references"].get<std::vector<float>>();
    const int n_r = static_cast<int>(sc.references.size());
    sc.uniform = n_r >= 2;
    for (int q = 0; q < n_r && sc.uniform; ++q)
      sc.uniform = std::fabs(sc.references[q] - static_cast<double>(q) / (n_r - 1)) < 1e-6;
    auto q_raw = v["quantiles"].get<std::vector<std::vector<float>>>();
    const int n_q = static_cast<int>(q_raw.size());
    const int n_f = n_q > 0 ? static_cast<int>(q_raw[0].size()) : 0;
    sc.n_features = n_f;
    sc.quantiles_by_feat.resize(n_f);
    for (int f = 0; f < n_f; ++f) {
      sc.quantiles_by_feat[f].resize(n_q);
      for (int q = 0; q < n_q; ++q)
        sc.quantiles_by_feat[f][q] = q_raw[q][f];
    }
    return sc;
  };

  // scalers.json
  {
    auto j = open_json("scalers.json");
    for (auto& [det, v] : j.items())
      art.scalers[det] = parse_scaler(v);
  }

  // side_tables.json (optional)
  if (std::ifstream(dir + "side_tables.json").good()) {
    auto j = open_json("side_tables.json");
    for (auto& [det, v] : j.items()) {
      SideTable st;
      st.n_max = v["n_max"].get<int>();
      for (auto& [k, row] : v["by_pattern"].items())
        st.by_pattern[k] = row.get<std::vector<double>>();
      st.def = v["default"].get<std::vector<double>>();
      st.scaler_A = parse_scaler(v["scalers"]["A"]);
      st.scaler_C = parse_scaler(v["scalers"]["C"]);
      art.sides[det] = std::move(st);
      LOG(info) << det << ": generated per side (side_tables.json)";
    }
  }

  // flow_features.json
  {
    auto j = open_json("flow_features.json");
    for (auto& [det, v] : j.items())
      art.features[det] = v.get<std::vector<std::string>>();
  }

  // fv0_satellites.json (optional)
  if (std::ifstream(dir + "fv0_satellites.json").good()) {
    auto j = open_json("fv0_satellites.json");
    art.fv0_satellites.on = true;
    for (int i = 0; i < 2; ++i) {
      art.fv0_satellites.lead_bin_feature[i] = j["lead_bins"][i]["feature"].get<int>();
      art.fv0_satellites.lead_bin_edges[i] = j["lead_bins"][i]["edges"].get<std::vector<double>>();
    }
    for (auto& [k, v] : j["sets"].items()) { // "cell_group_bin0_bin1"
      int c[4];
      std::sscanf(k.c_str(), "%d_%d_%d_%d", &c[0], &c[1], &c[2], &c[3]);
      art.fv0_satellites.sets[Fv0Satellites::key(c[0], c[1], c[2], c[3])] = v.get<std::vector<std::vector<float>>>();
    }
    LOG(info) << "FV0: leader + real satellite sets (fv0_satellites.json)";
  }

  // ft0_clusters.json (optional): needs the FT0Hit.logNpe feature
  if (std::ifstream(dir + "ft0_clusters.json").good()) {
    auto j = open_json("ft0_clusters.json");
    const auto& names = art.features["FT0"];
    if (std::find(names.begin(), names.end(), "FT0Hit.logNpe") == names.end()) {
      LOG(fatal) << "ft0_clusters.json present but FT0 does not generate FT0Hit.logNpe";
    }
    art.ft0_clusters.on = true;
    art.ft0_clusters.n_edges = j["dt_ns"]["n_edges"].get<std::vector<int>>();
    art.ft0_clusters.dt_q = j["dt_ns"]["quantiles"].get<std::vector<std::vector<float>>>();
    if (j.contains("satellites")) {
      art.ft0_clusters.lead_n_edges = j["satellites"]["lead_n_edges"].get<std::vector<int>>();
      for (auto& [k, v] : j["satellites"]["sets"].items()) {
        const auto u = k.find('_');
        art.ft0_clusters.sat_sets[Ft0Clusters::sat_key(std::stoi(k.substr(0, u)), std::stoi(k.substr(u + 1)))] =
          v.get<std::vector<std::vector<float>>>();
      }
    }
    if (art.ft0_clusters.dt_q.size() + 1 != art.ft0_clusters.n_edges.size()) {
      LOG(fatal) << "ft0_clusters.json: quantile tables do not match n_edges";
    }
    LOG(info) << "FT0: generated per channel cluster (ft0_clusters.json)";
  }

  // hit_count_cdfs.json
  {
    auto j = open_json("hit_count_cdfs.json");
    for (auto& [det, pat_map] : j.items())
      for (auto& [pat, entry] : pat_map.items()) {
        HitPmf pmf;
        pmf.vals = entry["vals"].get<std::vector<int>>();
        pmf.probs = entry["probs"].get<std::vector<double>>();
        art.cdfs[det][pat] = std::move(pmf);
      }
  }

  // patterns.json
  {
    auto j = open_json("patterns.json");
    art.patterns = j["patterns"].get<std::vector<std::vector<std::string>>>();
    art.probs = j["probs"].get<std::vector<double>>();
  }

  // ONNX sessions
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(n_threads);
  // One intra-op pool per detector session is unavoidable here.
  // Since the five detectors are sampled one after the other,
  // four of the five pools are always idle. Parking idle threads
  // instead of spinning keeps "-j N" to about N *busy* threads
  opts.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning, "0");
  opts.AddConfigEntry(kOrtSessionOptionsConfigAllowInterOpSpinning, "0");
  // The model is a plain sequential MLP: there is no node-level parallelism to
  // exploit, so a wider inter-op pool is just overhead.
  opts.SetInterOpNumThreads(1);
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

  LOG(info) << "  Loading ONNX sessions:\n";
  // Where each model comes from:
  //  1. <dir>/cfm_<DET>.onnx, if the artefact directory ships the model itself;
  //  2. <onnx_dir>/cfm_<DET>.onnx (download/cache dir), only if <dir>/models_onnx.json
  //     lists DET, i.e. the model belongs to these artefacts and download_models() put it there;
  //  3. ./cfm_<DET>.onnx (legacy behaviour).
  // The artefact directory takes precedence over the cache: the cache
  // (${ALICEO2_CCDB_LOCALCACHE}/QEDFastGen/) may hold models of a different artefact set
  // (e.g. the production ones), which would be silently paired with these tables.
  // Only the selected detectors need a session.
  std::set<std::string> downloadable;
  {
    std::ifstream fj(dir + "models_onnx.json");
    if (fj) {
      for (const auto& [det, val] : json::parse(fj).items())
        downloadable.insert(det);
    }
  }
  for (const auto& det : art.sim_detectors) {
    const std::string fname = "cfm_" + det + ".onnx";
    std::string path;
    if (std::filesystem::exists(dir + fname))
      path = dir + fname;
    else if (downloadable.count(det) && std::filesystem::exists(onnx_dir + fname))
      path = onnx_dir + fname;
    else if (std::filesystem::exists(fname))
      path = fname;
    else {
      LOG(fatal) << "Error: Cannot find " << fname << " in " << dir
                 << (downloadable.count(det) ? ", " + onnx_dir : std::string()) << " or ./";
      exit(1);
    }
    LOG(info) << "    " << det << ": " << path << "\n";
    OrtSession os;
    os.session = std::make_unique<Ort::Session>(ort_env(), path.c_str(), opts);
    for (size_t i = 0; i < os.session->GetInputCount(); ++i) {
      auto name = os.session->GetInputNameAllocated(i, os.allocator);
      os.input_names_str.emplace_back(name.get());
    }
    for (size_t i = 0; i < os.session->GetOutputCount(); ++i) {
      auto name = os.session->GetOutputNameAllocated(i, os.allocator);
      os.output_names_str.emplace_back(name.get());
    }
    for (const auto& s : os.input_names_str)
      os.input_names.push_back(s.c_str());
    for (const auto& s : os.output_names_str)
      os.output_names.push_back(s.c_str());

    LOG(info) << "    ok  " << det << "\n";
    art.sessions[det] = std::move(os);
  }

  return art;
}

// -- Full feature layout
// The hit makers below and the channel finder index the production feature layout.  An artefact may generate
// only a subset (what the digitiser reads, export_slim.py): generated features are placed by name, the rest get
// defaults -- start position = end position, momentum / energies / HitValue 0.
static const std::map<std::string, std::vector<std::string>> kFullLayout = {
  {"FDD", {"FDDHit.mPos.fCoordinates.fX", "FDDHit.mPos.fCoordinates.fY", "FDDHit.mPos.fCoordinates.fZ", "FDDHit.mTime",
           "FDDHit.mHitValue", "FDDHit.mNphot"}},
  {"FT0", {"FT0Hit.mPos.fCoordinates.fX", "FT0Hit.mPos.fCoordinates.fY", "FT0Hit.mPos.fCoordinates.fZ", "FT0Hit.mTime",
           "FT0Hit.mHitValue", "FT0Hit.logNpe"}}, // logNpe: clusters only (ft0_clusters.json)
  {"FV0", {"FV0Hit.mPos.fCoordinates.fX", "FV0Hit.mPos.fCoordinates.fY", "FV0Hit.mPos.fCoordinates.fZ", "FV0Hit.mTime",
           "FV0Hit.mHitValue", "FV0Hit.mMomentumStart.fCoordinates.fX", "FV0Hit.mMomentumStart.fCoordinates.fY",
           "FV0Hit.mMomentumStart.fCoordinates.fZ", "FV0Hit.mPositionStart.fCoordinates.fX",
           "FV0Hit.mPositionStart.fCoordinates.fY", "FV0Hit.mPositionStart.fCoordinates.fZ", "FV0Hit.mEnergyStart"}}};

/// for each slot of the full layout, the index of the generated feature (-1: not generated); empty: nothing to do
static std::vector<int> full_layout_map(const std::string& det, const std::vector<std::string>& names)
{
  auto it = kFullLayout.find(det);
  if (it == kFullLayout.end() || it->second == names)
    return {};
  std::vector<int> map;
  for (const auto& full : it->second) {
    auto p = std::find(names.begin(), names.end(), full);
    map.push_back(p == names.end() ? -1 : int(p - names.begin()));
  }
  return map;
}

static std::vector<float> to_full_layout(const std::vector<int>& map, const std::vector<float>& hit)
{
  std::vector<float> full(map.size(), 0.f);
  for (size_t k = 0; k < map.size(); ++k)
    if (map[k] >= 0)
      full[k] = hit[map[k]];
  if (map.size() == 12) // FV0: start position = end position when not generated
    for (int k = 8; k < 11; ++k)
      if (map[k] < 0)
        full[k] = full[k - 8];
  return full;
}

// -- Simulation
// Event: maps each detector name to a list of hit feature-vectors [n_hits][n_features]
using Event = std::map<std::string, std::vector<std::vector<float>>>;

// Optional per-detector rejection step (ITS / MFT layer shares, QEDChipFrame.h): candidates are generated
// `oversample` times the hit count and accepted with `accept`; events short of accepted hits are topped up
// with further rounds, so the hit-count PMFs are kept and the accepted hits follow the corrected distribution.
struct HitFilter {
  double oversample{1.};
  std::function<bool(const std::vector<float>&, std::mt19937&)> accept;
};

static std::vector<Event> simulate(int n_events, const Artefacts& art, std::mt19937& rng,
                                   const std::map<std::string, HitFilter>& filters = {})
{
  const auto& dets = art.detectors;         // full list: defines the context-vector layout
  const auto& sim_dets = art.sim_detectors; // only these are sampled and returned

  // Stage 1: sample coincidence pattern for every event
  // std::discrete_distribution is a random number distribution that produces integers on the interval [0, n) according to the discrete probability distribution defined by the provided weights (probs).
  // Unfortunately I didn't find a way in ROOT to do this, so using the STL version.
  // This samples which detectors are active
  std::discrete_distribution<int> pat_dist(art.probs.begin(), art.probs.end());
  std::vector<int> chosen(n_events);
  for (int i = 0; i < n_events; ++i)
    chosen[i] = pat_dist(rng);

  // Build context row cache (one row per unique pattern)
  std::map<std::string, std::vector<float>> ctx_cache;
  for (const auto& pat : art.patterns) {
    std::string key = make_key(pat);
    if (ctx_cache.count(key))
      continue;
    std::vector<float> flags;
    flags.reserve(dets.size());
    for (const auto& d : dets)
      flags.push_back(std::find(pat.begin(), pat.end(), d) != pat.end() ? 1.f : 0.f);
    ctx_cache[key] = std::move(flags);
  }

  // Stage 2: sample hit counts per active detector.
  struct HitEntry { int ev_idx; int n_hits; std::string pkey; int side{-1}; }; // side: 1 = A, 0 = C
  std::map<std::string, std::vector<HitEntry>> det_entries;

  for (int i = 0; i < n_events; ++i) {
    const auto& pat = art.patterns[chosen[i]];
    if (pat.empty())
      continue; // empty pattern – no hits for any detector
    std::string pkey = make_key(pat);

    for (const auto& det : sim_dets) {
      bool active = std::find(pat.begin(), pat.end(), det) != pat.end();
      if (!active || !art.sessions.count(det))
        continue;

      const auto& cdf_map = art.cdfs.at(det);
      const HitPmf* pmf_ptr = nullptr;
      {
        auto it = cdf_map.find(pkey);
        if (it != cdf_map.end() && !it->second.vals.empty())
          pmf_ptr = &it->second;
        else {
          for (const auto& [k, v] : cdf_map)
            if (!v.vals.empty() && key_has(k, det)) {
              pmf_ptr = &v;
              break;
            }
        }
      }
      if (!pmf_ptr)
        continue;

      // Sample the number of hits for this detector in this event using the probability mass function (PMF)
      std::discrete_distribution<int> pmf_dist(pmf_ptr->probs.begin(), pmf_ptr->probs.end());
      int n_hits = pmf_ptr->vals[pmf_dist(rng)];
      if (n_hits == 0)
        continue;

      int side = -1;
      if (auto st = art.sides.find(det); st != art.sides.end())
        side = std::uniform_real_distribution<double>(0., 1.)(rng) < st->second.p_A(pkey, n_hits) ? 1 : 0;
      det_entries[det].push_back({i, n_hits, pkey, side});
    }
  }

  // Stage 3: ODE integration from x_0 ~ N(0,I) at t=0 to the data sample at t=1,
  // with dt = 1/cfm_steps and the velocity MLP (x_t, t_vec, ctx) -> velocity:
  //   euler    (1 ONNX call/step):  x += dt * v(x, t)
  //   midpoint (2 ONNX calls/step): k1 = v(x, t);  x += dt * v(x + dt/2*k1, t + dt/2)
  // The midpoint (RK2) rule is the notebook default since 2026-07: at the same
  // total number of MLP calls it removes almost all integration error
  // (measured KS mean 0.0151 for midpoint-5 vs 0.0347 for euler-10).
  const float dt = 1.0f / static_cast<float>(art.cfm_steps);
  const bool use_midpoint = (art.cfm_method == "midpoint");

  // Normal distribution provides the starting noise for the features
  std::normal_distribution<float> normal(0.f, 1.f);
  std::map<std::string, std::map<int, std::vector<std::vector<float>>>> all_hits;
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // generated hits of each entry, in entry order
  auto generate = [&](const std::string& det, const std::vector<HitEntry>& entries) {
    std::vector<std::vector<std::vector<float>>> gen;
    gen.reserve(entries.size());
    const QuantileScaler& sc     = art.scalers.at(det);
    int n_feat                   = art.n_features.at(det);
    const OrtSession& os         = art.sessions.at(det);
    const SideTable* side_tab    = art.sides.count(det) ? &art.sides.at(det) : nullptr;
    const int n_ctx              = art.n_ctx + (side_tab ? 1 : 0); // + side column

    int total = 0;
    for (const auto& e : entries)
      total += e.n_hits;

    std::vector<float> x_data(total * n_feat);
    for (auto& v : x_data)
      v = normal(rng);

    std::vector<float> ctx_data(total * n_ctx);
    {
      int off = 0;
      for (const auto& e : entries) {
        const std::vector<float>& ctx_row = ctx_cache.at(e.pkey);
        for (int r = 0; r < e.n_hits; ++r) {
          std::copy(ctx_row.begin(), ctx_row.end(), ctx_data.begin() + (off + r) * n_ctx);
          if (side_tab)
            ctx_data[(off + r) * n_ctx + art.n_ctx] = static_cast<float>(e.side);
        }
        off += e.n_hits;
      }
    }

    // t_vec / x_half are reused across evaluations and slices
    std::vector<float> t_vec;
    std::vector<float> x_half;

    // ONNX Runtime sizes the MLP activations to the batch it is handed, which caused
    // memory usage to peak badly. The rows are independent, so integrate them in
    // slices of at most kOrtBatchRows hits: identical arithmetic per row (the
    // output is bit-identical), bounded memory, and the smaller working set
    // also stays in cache, which makes it about 2x faster.
    for (int row0 = 0; row0 < total; row0 += kOrtBatchRows) {
      const int nrows = std::min(kOrtBatchRows, total - row0);
      const int sz = nrows * n_feat;

      float* x_slice = x_data.data() + static_cast<size_t>(row0) * n_feat;
      float* ctx_slice = ctx_data.data() + static_cast<size_t>(row0) * n_ctx;

      t_vec.resize(nrows);
      std::array<int64_t, 2> x_shape{nrows, n_feat};
      std::array<int64_t, 1> t_shape{nrows};
      std::array<int64_t, 2> c_shape{nrows, n_ctx};

      // One velocity evaluation: returns Run() output holding v(x_in, t_scalar, ctx).
      auto eval_velocity = [&](float* x_in, float t_scalar) {
        std::fill(t_vec.begin(), t_vec.end(), t_scalar);

        Ort::Value x_tensor = Ort::Value::CreateTensor<float>(
          mem_info, x_in, static_cast<size_t>(sz),
          x_shape.data(), x_shape.size());
        Ort::Value t_tensor = Ort::Value::CreateTensor<float>(
          mem_info, t_vec.data(), static_cast<size_t>(nrows),
          t_shape.data(), t_shape.size());
        Ort::Value c_tensor = Ort::Value::CreateTensor<float>(
          mem_info, ctx_slice, static_cast<size_t>(nrows) * n_ctx,
          c_shape.data(), c_shape.size());

        std::vector<Ort::Value> inputs;
        inputs.push_back(std::move(x_tensor));
        inputs.push_back(std::move(t_tensor));
        inputs.push_back(std::move(c_tensor));

        return os.session->Run(
          Ort::RunOptions{nullptr},
          os.input_names.data(), inputs.data(), inputs.size(),
          os.output_names.data(), os.output_names.size());
      };

      if (use_midpoint)
        x_half.resize(sz);

      for (int step = 0; step < art.cfm_steps; ++step) {
        const float t0 = step * dt;
        if (use_midpoint) {
          // k1 = v(x, t);  x += dt * v(x + dt/2*k1, t + dt/2)
          auto out1 = eval_velocity(x_slice, t0);
          const float* k1 = out1[0].GetTensorData<float>();
          for (int k = 0; k < sz; ++k)
            x_half[k] = x_slice[k] + 0.5f * dt * k1[k];
          auto out2 = eval_velocity(x_half.data(), t0 + 0.5f * dt);
          const float* v2 = out2[0].GetTensorData<float>();
          for (int k = 0; k < sz; ++k)
            x_slice[k] += dt * v2[k];
        } else {
          // x += dt * v(x, t)
          auto out = eval_velocity(x_slice, t0);
          const float* vel = out[0].GetTensorData<float>();
          for (int k = 0; k < sz; ++k)
            x_slice[k] += vel[k] * dt;
        }
      }
    }

    // Cylindrical position features: a feature pair named "<prefix>.fR" / "<prefix>.fPhi" in
    // flow_features.json is generated as (r, phi) and converted back to (x, y) in place after the
    // inverse scaling, so the hit makers below still receive cartesian coordinates.  Layered
    // detectors (ITS) sit on thin cylinders that are sharp in r but blurred when x and y are
    // generated separately.  Artefacts without such names are unaffected.
    std::vector<std::pair<int, int>> cyl_pairs;
    {
      const auto& names = art.features.at(det);
      const std::string R = ".fR", PHI = ".fPhi";
      for (int i = 0; i < static_cast<int>(names.size()); ++i) {
        const auto& n = names[i];
        if (n.size() <= R.size() || n.compare(n.size() - R.size(), R.size(), R) != 0)
          continue;
        const std::string phi_name = n.substr(0, n.size() - R.size()) + PHI;
        for (int j = 0; j < static_cast<int>(names.size()); ++j)
          if (names[j] == phi_name)
            cyl_pairs.emplace_back(i, j);
      }
    }

    const auto layout = full_layout_map(det, art.features.at(det));
    const float* hits_ptr = x_data.data();
    int offset = 0;
    for (const auto& e : entries) {
      const QuantileScaler& esc = side_tab ? (e.side == 1 ? side_tab->scaler_A : side_tab->scaler_C) : sc;
      std::vector<std::vector<float>> ev_hits;
      ev_hits.reserve(e.n_hits);
      for (int r = 0; r < e.n_hits; ++r) {
        std::vector<float> hit(hits_ptr + (offset + r) * n_feat,
                               hits_ptr + (offset + r) * n_feat + n_feat);
        esc.inverse(hit);
        for (const auto& [ir, ip] : cyl_pairs) {
          const float r = hit[ir], phi = hit[ip];
          hit[ir] = r * std::cos(phi);
          hit[ip] = r * std::sin(phi);
        }
        ev_hits.push_back(layout.empty() ? std::move(hit) : to_full_layout(layout, hit));
      }
      gen.push_back(std::move(ev_hits));
      offset += e.n_hits;
    }
    return gen;
  };

  for (const auto& det : sim_dets) {
    if (!det_entries.count(det) || det_entries.at(det).empty())
      continue;
    const auto& entries = det_entries.at(det);
    auto filt = filters.find(det);
    if (filt == filters.end()) {
      auto gen = generate(det, entries);
      for (size_t k = 0; k < entries.size(); ++k)
        all_hits[det][entries[k].ev_idx] = std::move(gen[k]);
      continue;
    }
    // rejection rounds: entry k still needs need[k] hits
    const auto& f = filt->second;
    auto n_cand = [&](int need) { return std::max(1, static_cast<int>(std::ceil(need * f.oversample))); };
    std::vector<int> need(entries.size());
    std::vector<size_t> todo(entries.size());
    for (size_t k = 0; k < entries.size(); ++k) {
      need[k] = entries[k].n_hits;
      todo[k] = k;
      all_hits[det][entries[k].ev_idx].reserve(need[k]);
    }
    for (int round = 0; round < 50 && !todo.empty(); ++round) {
      std::vector<HitEntry> batch;
      batch.reserve(todo.size());
      for (size_t k : todo) {
        batch.push_back(entries[k]);
        batch.back().n_hits = n_cand(need[k]);
      }
      auto gen = generate(det, batch);
      std::vector<size_t> next;
      for (size_t b = 0; b < todo.size(); ++b) {
        const size_t k = todo[b];
        auto& out = all_hits[det][entries[k].ev_idx];
        for (auto& hit : gen[b]) {
          if (need[k] > 0 && f.accept(hit, rng)) {
            out.push_back(std::move(hit));
            --need[k];
          }
        }
        if (need[k] > 0)
          next.push_back(k);
      }
      todo.swap(next);
    }
  }

  // Assemble per-event result maps
  std::vector<Event> results(n_events);
  for (int i = 0; i < n_events; ++i)
    for (const auto& det : sim_dets)
      if (all_hits.count(det) && all_hits.at(det).count(i))
        results[i][det] = std::move(all_hits[det][i]);

  return results;
}

// -- Convert CFM features to FDD Hit
static o2::fdd::Hit make_fdd_hit(int trackID, int detID, const std::vector<float>& f)
{
  TVector3 pos(f[0], f[1], f[2]);
  int nPhot = static_cast<int>(std::lround(f[5]));
  if (nPhot < 0)
    nPhot = 0;
  return o2::fdd::Hit(trackID, detID, pos, static_cast<double>(f[3]),
                      static_cast<double>(f[4]), nPhot);
}

// --Convert CFM features to FT0 HitType
static o2::ft0::HitType make_ft0_hit(int trackID, int detID, const std::vector<float>& f)
{
  return o2::ft0::HitType(f[0], f[1], f[2],
                          f[3], f[4],
                          trackID, detID);
}

// -- Convert CFM features to FV0 Hit
// NOTE: FV0Hit.mTime is stored in seconds in O2 ROOT files.  The CFM scaler was
// trained with mTime converted to nanoseconds (to avoid the sklearn
// QuantileTransformer BOUNDS_THRESHOLD=1e-7 clipping bug).  Convert back here.
static o2::fv0::Hit make_fv0_hit(int trackID, int detID, const std::vector<float>& f)
{
  o2::math_utils::Point3D<float> startPos(f[8], f[9], f[10]);
  o2::math_utils::Point3D<float> endPos(f[0], f[1], f[2]);
  o2::math_utils::Vector3D<float> startMom(f[5], f[6], f[7]);
  return o2::fv0::Hit(trackID, detID,
                      startPos, endPos, startMom,
                      static_cast<double>(f[11]),         // startE
                      static_cast<double>(f[3]) * 1e-9,  // endTime  (ns to s)
                      static_cast<double>(f[4]),          // eLoss
                      11);                                // default PDG: electron
}

// -- Convert CFM features to ITSMFT Hit (shared by ITS and MFT)
// NOTE: ITSHit/MFTHit.mTime is stored in seconds in O2 ROOT files.  Same
// ns-to-s back-conversion as FV0 (see above).
static o2::itsmft::Hit make_itsmft_hit(int trackID, int detID, const std::vector<float>& f)
{
  TVector3 startPos(f[8], f[9], f[10]);
  TVector3 endPos(f[0], f[1], f[2]);
  TVector3 mom(f[5], f[6], f[7]);
  return o2::itsmft::Hit(trackID, detID,
                         startPos, endPos, mom,
                         static_cast<double>(f[11]),        // startE
                         static_cast<double>(f[3]) * 1e-9, // endTime  (ns to s)
                         static_cast<double>(f[4]),         // eLoss
                         o2::itsmft::Hit::kTrackEntering,   // startStatus
                         o2::itsmft::Hit::kTrackExiting);   // endStatus
}

// -- ITSMFT hit with the segment, momentum and Edep rebuilt in the frame of its chip (QEDChipFrame.h)
// (with maxComp > 0: also up to maxComp companion hits on the same chip, in comps)
static o2::itsmft::Hit make_chip_frame_hit(bool its, int trackID, int chip, const std::vector<float>& f,
                                           const QEDChipFrame& chipFrame, std::mt19937& rng, int maxComp = 0,
                                           std::vector<o2::itsmft::Hit>* comps = nullptr)
{
  std::array<double, 3> start{f[8], f[9], f[10]}, end{f[0], f[1], f[2]}, mom{f[5], f[6], f[7]};
  double edep = f[4];
  std::vector<QEDChipFrame::Companion> cs;
  chipFrame.rebuild(its, chip, start, end, mom, edep, rng, maxComp, &cs);
  for (const auto& c : cs) {
    const double p2 = c.mom[0] * c.mom[0] + c.mom[1] * c.mom[1] + c.mom[2] * c.mom[2];
    comps->emplace_back(trackID, chip, TVector3(c.start[0], c.start[1], c.start[2]), TVector3(c.end[0], c.end[1], c.end[2]),
                        TVector3(c.mom[0], c.mom[1], c.mom[2]), std::sqrt(p2 + 0.000511 * 0.000511), (f[3] + c.dt) * 1e-9, c.edep,
                        o2::itsmft::Hit::kTrackEntering, o2::itsmft::Hit::kTrackExiting);
  }
  return o2::itsmft::Hit(trackID, chip, TVector3(start[0], start[1], start[2]), TVector3(end[0], end[1], end[2]),
                         TVector3(mom[0], mom[1], mom[2]), static_cast<double>(f[11]), static_cast<double>(f[3]) * 1e-9, edep,
                         o2::itsmft::Hit::kTrackEntering, o2::itsmft::Hit::kTrackExiting);
}

// -- Incremental per-detector Hits.root writer
// The files/trees are opened once, then fill() is called per simulated chunk of
// events and streams the hits to disk immediately.  This bounds peak memory to
// one chunk instead of the full generation (the previous version held all
// events in RAM before writing, which exhausted memory around 180k events).
struct HitWriter {
  std::vector<o2::fdd::Hit> fdd_hits;
  std::vector<o2::ft0::HitType> ft0_hits;
  std::vector<o2::fv0::Hit> fv0_hits;
  std::vector<o2::itsmft::Hit> its_hits;
  std::vector<o2::itsmft::Hit> mft_hits;

  TFile *fdd_file{nullptr}, *ft0_file{nullptr}, *fv0_file{nullptr},
        *its_file{nullptr}, *mft_file{nullptr};
  TTree *fdd_tree{nullptr}, *ft0_tree{nullptr}, *fv0_tree{nullptr},
        *its_tree{nullptr}, *mft_tree{nullptr};
  bool has_fdd{}, has_ft0{}, has_fv0{}, has_its{}, has_mft{};

  // Accumulated statistics across all chunks (for the final summary)
  std::map<std::string, int> n_active, n_hits;

  // Channel / chip ID of each hit from its position in the geometry (as the full simulation assigns
  // it).  Without a finder every hit gets ID 0, i.e. all signal lands in one digitiser channel.
  // A hit with no sensitive volume nearby cannot have come from the detector and is not written.
  const QEDChannelFinder* finder = nullptr;
  std::map<std::string, long> n_dropped;
  int channel(const std::string& det, const std::vector<float>& f)
  {
    if (!finder)
      return 0;
    int id = det == "FDD"   ? finder->fdd(f[0], f[1], f[2])
             : det == "FT0" ? finder->ft0(f[0], f[1], f[2])
             : det == "FV0" ? finder->fv0(f[8], f[9], f[10], f[0], f[1], f[2])
             : det == "ITS" ? finder->its(f[8], f[9], f[10], f[0], f[1], f[2])
                            : finder->mft(f[8], f[9], f[10], f[0], f[1], f[2]);
    if (id < 0)
      ++n_dropped[det];
    return id;
  }
  long n_events_total{0};

  // ITS / MFT segments and Edep rebuilt in the chip frame (needs the finder: the chip); without it
  // the generated segments are written as they are, and the digitiser fires almost no pixels for them
  const QEDChipFrame* chip_frame = nullptr;
  std::mt19937 rng_chip_frame;
  // FT0 clusters (ft0_clusters.json): expanded into their hits, with their own random stream
  const Ft0Clusters* ft0_clusters = nullptr;
  std::mt19937 rng_ft0;
  // FV0 satellites (fv0_satellites.json), with their own random stream
  const Fv0Satellites* fv0_satellites = nullptr;
  std::mt19937 rng_fv0;
  // ITS / MFT hits of one event.  With chains in the chip-frame tables, companions of a leader (QEDChipFrame.h) take
  // the slots of later hits of the event, so the number of hits is kept.
  void itsmft_hits(bool its, int trackID, const std::vector<std::vector<float>>& hits, std::vector<o2::itsmft::Hit>& out)
  {
    const bool chains = chip_frame && chip_frame->hasChains();
    std::uniform_real_distribution<double> uni(0., 1.);
    std::vector<int> id(hits.size());
    std::vector<double> wc(hits.size(), 0.);
    for (size_t j = 0; j < hits.size(); ++j) {
      const auto& f = hits[j];
      id[j] = channel(its ? "ITS" : "MFT", f);
      if (id[j] >= 0 && chains)
        wc[j] = chip_frame->companionShare(its, id[j], std::sqrt(f[5] * f[5] + f[6] * f[6] + f[7] * f[7]));
    }
    // hits lead in a weighted random order, the least companion-like first (weight 1 - companion share): soft hits
    // are left to be taken as companions, as in the full simulation.  A leader may take up to all hits still free,
    // chosen with weight companion share; those are then not written themselves.
    std::vector<size_t> order(hits.size());
    for (size_t j = 0; j < hits.size(); ++j)
      order[j] = j;
    if (chains) {
      std::vector<double> rk(hits.size());
      for (size_t j = 0; j < hits.size(); ++j)
        rk[j] = std::log(std::max(uni(rng_chip_frame), 1e-300)) / (1. - wc[j] + 1e-3);
      std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return rk[x] > rk[y]; });
    }
    std::vector<char> taken(hits.size(), 0);
    int n_free = 0;
    for (size_t j = 0; j < hits.size(); ++j)
      n_free += id[j] >= 0;
    std::vector<o2::itsmft::Hit> cs;
    // with "relocate": a leader on a chip already holding a chip-event of this event is turned to a random azimuth
    // (up to 16 tries for a free chip; the layer is kept): unrelated real tracks rarely share a chip
    const bool relocate = chains && chip_frame->relocate() && finder;
    std::vector<int> used;
    std::vector<float> rot;
    for (size_t j : order) {
      if (id[j] < 0 || taken[j])
        continue;
      taken[j] = 1;
      --n_free;
      if (!chip_frame) {
        out.push_back(make_itsmft_hit(trackID, id[j], hits[j]));
        continue;
      }
      const std::vector<float>* h = &hits[j];
      if (relocate && std::find(used.begin(), used.end(), id[j]) != used.end()) {
        for (int t = 0; t < 16; ++t) {
          const double a = 2 * M_PI * uni(rng_chip_frame), ca = std::cos(a), sa = std::sin(a);
          rot = hits[j];
          for (int b : {0, 5, 8}) { // end, momentum, start
            rot[b] = ca * hits[j][b] - sa * hits[j][b + 1];
            rot[b + 1] = sa * hits[j][b] + ca * hits[j][b + 1];
          }
          const auto& f = rot;
          const int c = its ? finder->its(f[8], f[9], f[10], f[0], f[1], f[2]) : finder->mft(f[8], f[9], f[10], f[0], f[1], f[2]);
          if (c >= 0 && std::find(used.begin(), used.end(), c) == used.end()) {
            id[j] = c;
            h = &rot;
            break;
          }
        }
      }
      used.push_back(id[j]);
      cs.clear();
      out.push_back(make_chip_frame_hit(its, trackID, id[j], *h, *chip_frame, rng_chip_frame, chains ? n_free : 0, &cs));
      out.insert(out.end(), cs.begin(), cs.end());
      for (size_t c = 0; c < cs.size(); ++c) { // free hits whose slots the companions take
        double sum = 0;
        for (size_t k = 0; k < hits.size(); ++k)
          sum += (id[k] >= 0 && !taken[k]) ? wc[k] + 1e-9 : 0.;
        double x = uni(rng_chip_frame) * sum;
        size_t pick = hits.size();
        for (size_t k = 0; k < hits.size(); ++k) {
          if (id[k] >= 0 && !taken[k]) {
            pick = k;
            if ((x -= wc[k] + 1e-9) < 0)
              break;
          }
        }
        taken[pick] = 1;
        --n_free;
      }
    }
  }



  void open(const Artefacts& art, const std::string& out_dir, const std::string& prefix)
  {
    auto open_file = [&](const std::string& fname) -> std::pair<TFile*, TTree*> {
      // ZSTD 5 (ROOT 505) instead of the zlib-1 default: same size, 40 % faster to write, 2x faster for the digitiser to read
      TFile* f = TFile::Open(fname.c_str(), "RECREATE", "", 505);
      if (!f || f->IsZombie()) {
        LOG(fatal) << "Error: Cannot create file " << fname;
        exit(1);
      }
      auto* t = new TTree("o2sim", "o2sim");
      return {f, t};
    };

    has_fdd = std::count(art.sim_detectors.begin(), art.sim_detectors.end(), "FDD");
    has_ft0 = std::count(art.sim_detectors.begin(), art.sim_detectors.end(), "FT0");
    has_fv0 = std::count(art.sim_detectors.begin(), art.sim_detectors.end(), "FV0");
    has_its = std::count(art.sim_detectors.begin(), art.sim_detectors.end(), "ITS");
    has_mft = std::count(art.sim_detectors.begin(), art.sim_detectors.end(), "MFT");

    if (has_fdd) {
      std::tie(fdd_file, fdd_tree) = open_file(out_dir + prefix + "_HitsFDD.root");
      fdd_tree->Branch("FDDHit", &fdd_hits);
    }
    if (has_ft0) {
      std::tie(ft0_file, ft0_tree) = open_file(out_dir + prefix + "_HitsFT0.root");
      ft0_tree->Branch("FT0Hit", &ft0_hits);
    }
    if (has_fv0) {
      std::tie(fv0_file, fv0_tree) = open_file(out_dir + prefix + "_HitsFV0.root");
      fv0_tree->Branch("FV0Hit", &fv0_hits);
    }
    if (has_its) {
      std::tie(its_file, its_tree) = open_file(out_dir + prefix + "_HitsITS.root");
      its_tree->Branch("ITSHit", &its_hits);
    }
    if (has_mft) {
      std::tie(mft_file, mft_tree) = open_file(out_dir + prefix + "_HitsMFT.root");
      mft_tree->Branch("MFTHit", &mft_hits);
    }
  }

  void fill(const std::vector<Event>& events)
  {
    for (const auto& event : events) {
      const int trackID = 0;

      if (has_fdd) {
        fdd_hits.clear();
        auto it = event.find("FDD");
        if (it != event.end()) {
          for (const auto& feat : it->second) {
            const int id = channel("FDD", feat);
            if (id >= 0)
              fdd_hits.push_back(make_fdd_hit(trackID, id, feat));
          }
          if (!it->second.empty()) {
            ++n_active["FDD"];
            n_hits["FDD"] += static_cast<int>(it->second.size());
          }
        }
        fdd_file->cd();
        fdd_tree->Fill();
      }

      if (has_ft0) {
        ft0_hits.clear();
        auto it = event.find("FT0");
        if (it != event.end()) {
          std::uniform_real_distribution<double> uni(0., 1.);
          for (const auto& feat : it->second) {
            const int id = channel("FT0", feat);
            if (id < 0)
              continue;
            if (!ft0_clusters) {
              ft0_hits.push_back(make_ft0_hit(trackID, id, feat));
              continue;
            }
            std::vector<float> h(feat);
            h[4] = 0.f; // HitValue (the digitiser skips hits with HitValue > 0)
            auto cluster = [&](int cid, int n, float t) { // n hits in channel cid at h's position, around time t
              for (int k = 0; k < n; ++k) {
                h[3] = t + (n > 1 ? ft0_clusters->dt(n, uni(rng_ft0)) : 0.f);
                ft0_hits.push_back(make_ft0_hit(trackID, cid, h));
              }
            };
            const int n = ft0_clusters->n_hits(feat[5]); // the leader
            cluster(id, n, feat[3]);
            const auto* s = ft0_clusters->satellites(id, n, uni(rng_ft0));
            for (int k = 0; s && k < static_cast<int>((*s)[0]); ++k) { // its satellites
              const float* r = s->data() + 1 + 6 * k;
              h[0] = r[1], h[1] = r[2], h[2] = r[3];
              cluster(static_cast<int>(r[0]), static_cast<int>(r[5]), feat[3] + r[4]);
            }
          }
          if (!it->second.empty()) {
            ++n_active["FT0"];
            n_hits["FT0"] += static_cast<int>(it->second.size());
          }
        }
        ft0_file->cd();
        ft0_tree->Fill();
      }

      if (has_fv0) {
        fv0_hits.clear();
        auto it = event.find("FV0");
        if (it != event.end()) {
          const auto has = [&](const char* d) { auto e = event.find(d); return e != event.end() && !e->second.empty(); };
          const int group = has("FT0") + 2 * has("ITS"); // satellite library group
          std::vector<std::pair<int, std::vector<float>>> sats;
          for (const auto& feat : it->second) {
            const int id = channel("FV0", feat);
            if (id < 0)
              continue;
            fv0_hits.push_back(make_fv0_hit(trackID, id, feat));
            if (fv0_satellites) {
              sats.clear();
              fv0_satellites->expand(feat, id, group, rng_fv0, [&](float x, float y, float z) { return finder ? finder->fv0(x, y, z, x, y, z) : -1; }, sats);
              for (const auto& [cid, h] : sats)
                fv0_hits.push_back(make_fv0_hit(trackID, cid, h));
            }
          }
          if (!it->second.empty()) {
            ++n_active["FV0"];
            n_hits["FV0"] += static_cast<int>(it->second.size());
          }
        }
        fv0_file->cd();
        fv0_tree->Fill();
      }

      if (has_its) {
        its_hits.clear();
        auto it = event.find("ITS");
        if (it != event.end()) {
          itsmft_hits(true, trackID, it->second, its_hits);
          if (!it->second.empty()) {
            ++n_active["ITS"];
            n_hits["ITS"] += static_cast<int>(it->second.size());
          }
        }
        its_file->cd();
        its_tree->Fill();
      }

      if (has_mft) {
        mft_hits.clear();
        auto it = event.find("MFT");
        if (it != event.end()) {
          itsmft_hits(false, trackID, it->second, mft_hits);
          if (!it->second.empty()) {
            ++n_active["MFT"];
            n_hits["MFT"] += static_cast<int>(it->second.size());
          }
        }
        mft_file->cd();
        mft_tree->Fill();
      }
    }
    n_events_total += static_cast<long>(events.size());
  }

  void close()
  {
    auto close_file = [](TFile* f, TTree* t) {
      if (!f)
        return;
      f->cd();
      t->Write("", TObject::kWriteDelete);
      f->Close();
      delete f;
    };
    close_file(fdd_file, fdd_tree);
    close_file(ft0_file, ft0_tree);
    close_file(fv0_file, fv0_tree);
    close_file(its_file, its_tree);
    close_file(mft_file, mft_tree);
    fdd_file = ft0_file = fv0_file = its_file = mft_file = nullptr;
  }

  void print_summary(const Artefacts& art) const
  {
    LOG(info) << "\n  Per-detector statistics:\n";
    for (const auto& det : art.sim_detectors) {
      std::string dropped;
      if (finder)
        dropped = "  not written (no sensitive volume nearby)=" + std::to_string(n_dropped.count(det) ? n_dropped.at(det) : 0);
      LOG(info) << "    " << det
                << "  active_events=" << (n_active.count(det) ? n_active.at(det) : 0)
                << "/" << n_events_total
                << "  total_hits=" << (n_hits.count(det) ? n_hits.at(det) : 0) << dropped << "\n";
    }
  }
};

// -- Entry point ---------------------------------------------------------------
namespace bpo = boost::program_options;

int main(int argc, char* argv[])
{
  // Single-thread by default: ONNX inference is fast enough per timeframe and
  // a 1-core task schedules better in full O2DPG workflows; use -j to raise it.
  const int default_threads = 1;

  bpo::options_description options("qedFastSimCFM options");
  options.add_options()
    ("models-dir,m", bpo::value<std::string>()->default_value("${O2_ROOT}/share/Generators/QEDFastGen"),
                                                                        "directory with CFM artefacts from fastsim_cfm.ipynb")
    ("nevents,n",    bpo::value<int>(),                                 "number of events to simulate (required unless --download-models)")
    ("output-dir,o", bpo::value<std::string>()->default_value("./"),    "directory where Hits.root files are written")
    ("prefix,p",     bpo::value<std::string>()->default_value("qed"), "file-name prefix")
    ("seed,s",       bpo::value<uint32_t>()->default_value(42u),        "RNG seed")
    ("threads,j",    bpo::value<int>()->default_value(default_threads), "ONNX Runtime intra-op threads; -j N really uses N threads (default 1)")
    ("chunk,c",      bpo::value<int>()->default_value(20000),           "events simulated and written per chunk (bounds peak memory)")
    ("detectors,d",  bpo::value<std::string>()->default_value("ALICE2"),   "comma-separated detectors to simulate (e.g. FT0,ITS), a group alias (ALICE2), or 'all'")
    ("download-models", "download the ONNX models into the cache directory and exit; run this once before starting (parallel) simulation tasks")
    ("geometry",     bpo::value<std::string>()->default_value(""),      "aligned geometry file: must be the one the digitisers load (<DigiParams.digitizationgeometry_prefix>_geometry-aligned.root, default o2sim_geometry-aligned.root, which is also used when this option is not given and the file exists); hits get the channel / chip ID of the volume at their position. 'none': every hit gets ID 0")
    ("no-chip-frame", "write the generated ITS / MFT segments as they are, instead of rebuilding them in the chip frame (chipframe.json in models-dir, needs --geometry)")
    ("help,h",       "produce help message");

  bpo::variables_map vm;
  try {
    bpo::store(bpo::parse_command_line(argc, argv, options), vm);
    if (vm.count("help")) {
      LOG(info) << options << "\n"
                << "Output files:\n"
                << "  <prefix>_HitsFDD.root  <prefix>_HitsFT0.root  <prefix>_HitsFV0.root\n"
                << "  <prefix>_HitsITS.root  <prefix>_HitsMFT.root\n";
      return 0;
    }
    bpo::notify(vm);
  } catch (const bpo::error& e) {
    LOG(fatal) << "Error parsing command-line arguments: " << e.what() << "\n\n" << options;
    return 1;
  }

  const bool download_only = vm.count("download-models") > 0;
  if (!download_only && !vm.count("nevents")) {
    LOG(error) << "Missing required option --nevents (-n)\n\n";
    std::cerr << options;
    return 1;
  }

  auto ensure_slash = [](std::string s) {
    if (!s.empty() && s.back() != '/')
      s += '/';
    return s;
  };

  // Tried to do this directly, but ROOT's TGrid::ExpandPathName returns a char* that must be freed with delete[], 
  // otherwise we get memory leaks
  auto expand = [](const std::string& s) -> std::string {
    char* p = gSystem->ExpandPathName(s.c_str());
    std::string result(p);
    delete[] p;
    return result;
  };

  const std::string models_dir = expand(ensure_slash(vm["models-dir"].as<std::string>()));
  const int n_events            = download_only ? 0 : vm["nevents"].as<int>();
  const std::string out_dir    = expand(ensure_slash(vm["output-dir"].as<std::string>()));
  const std::string prefix      = vm["prefix"].as<std::string>();
  const uint32_t seed           = vm["seed"].as<uint32_t>();
  const int n_threads           = std::max(1, vm["threads"].as<int>());
  const int chunk_size          = std::max(1, vm["chunk"].as<int>());
  const auto selected_dets      = parse_detector_list(vm["detectors"].as<std::string>());
  const std::string onnx_dir    = onnx_cache_dir();

  LOG(info) << "qedFastSimCFM - QED Conditional Flow Matching to AliceO2 Hits\n"
            << "  models_dir : " << models_dir << '\n'
            << "  onnx_cache : " << onnx_dir << '\n'
            << "  n_events   : " << n_events << '\n'
            << "  output_dir : " << out_dir << '\n'
            << "  prefix     : " << prefix << '\n'
            << "  seed       : " << seed << '\n'
            << "  threads    : " << n_threads << '\n'
            << "  chunk      : " << chunk_size << '\n'
            << "  detectors  : " << vm["detectors"].as<std::string>() << "\n\n";

  // Download ONNX models if models_onnx.json specifies alien:// or ccdb:// paths
  try {
    download_models(models_dir.c_str(), selected_dets, onnx_dir);
  } catch (const std::exception& e) {
    LOG(fatal) << "Error downloading models: " << e.what();
    return 2;
  }

  if (download_only) {
    // dedicated download step (e.g. the O2DPG qedmodeldownload task)
    LOG(info) << "Models available in " << onnx_dir << ":\n";
    if (selected_dets.empty()) {
      LOG(info) << "  (all detectors listed in models_onnx.json)\n";
    } else {
      for (const auto& det : selected_dets)
        LOG(info) << "  cfm_" << det << ".onnx\n";
    }
    return 0;
  }

  // Load artefacts
  LOG(info) << "Loading artefacts ...\n";
  Artefacts art;
  try {
    art = load_artefacts(models_dir.c_str(), n_threads, selected_dets, onnx_dir);
  } catch (const std::exception& e) {
    LOG(fatal) << "Error loading artefacts: " << e.what();
    return 2;
  }
  LOG(info) << "  Detectors : ";
  for (const auto& d : art.sim_detectors)
    LOG(info) << d << ' ';
  LOG(info) << "\n  Patterns  : " << art.patterns.size()
            << "\n  Sampler   : " << art.cfm_method << "-" << art.cfm_steps
            << "  (" << art.cfm_steps * (art.cfm_method == "midpoint" ? 2 : 1)
            << " MLP calls/sample)\n\n";

  // Simulate + write in chunks: each chunk is generated, streamed to the ROOT
  // trees, and freed before the next one starts, so peak memory is bounded by
  // chunk_size events regardless of the total generation size.
  std::mt19937 rng(seed);
  QEDChannelFinder finder;
  // The ITS / MFT hits are placed on the 30 um sensors with this geometry and read back by the digitisers with theirs:
  // with any other alignment (e.g. the ideal geometry) ~97 % of them miss the sensor and fire no pixel.
  std::string geom_file = expand(vm["geometry"].as<std::string>());
  if (geom_file.empty()) {
    const std::string def = o2::base::NameConf::getAlignedGeomFileName();
    if (!gSystem->AccessPathName(def.c_str())) {
      geom_file = def;
      LOG(info) << "No --geometry given: using " << def << " (what the digitisers load by default)";
    }
  } else if (geom_file == "none") {
    geom_file.clear();
  }
  if (!geom_file.empty()) {
    const char* o2root = std::getenv("O2_ROOT");
    try {
      finder.init(geom_file, std::string(o2root ? o2root : "") + "/share/Detectors/FT0/files/Sim2DataChannels.txt");
    } catch (const std::exception& e) {
      LOG(fatal) << "Error loading the geometry: " << e.what();
      return 2;
    }
    LOG(info) << "  Geometry  : " << geom_file << " (channel / chip IDs from the hit positions)\n";
  } else {
    LOG(warn) << "No geometry (no --geometry, no " << o2::base::NameConf::getAlignedGeomFileName()
              << "): every hit gets channel / chip ID 0, so the digitisers put all signal in one channel";
  }

  QEDChipFrame chipFrame;
  if (finder.ready() && !vm.count("no-chip-frame") && std::ifstream(models_dir + "chipframe.json").good()) {
    try {
      chipFrame.init(models_dir + "chipframe.json");
    } catch (const std::exception& e) {
      LOG(fatal) << "Error loading chipframe.json: " << e.what();
      return 2;
    }
    LOG(info) << "  Chip frame: ITS / MFT segments and Edep rebuilt in the chip frame (chipframe.json)\n";
  } else if (finder.ready() && !vm.count("no-chip-frame")) {
    LOG(warn) << "No chipframe.json in " << models_dir << ": ITS / MFT segments written as generated (few digits)";
  }

  // layer-share correction of the ITS / MFT hits (QEDChipFrame.h)
  std::map<std::string, HitFilter> filters;
  for (bool its : {true, false}) {
    if (!chipFrame.ready() || chipFrame.layerAccept(its).empty())
      continue;
    filters[its ? "ITS" : "MFT"] = {chipFrame.layerOversample(its), [&finder, &chipFrame, its](const std::vector<float>& f, std::mt19937& r) {
      const int id = its ? finder.its(f[8], f[9], f[10], f[0], f[1], f[2]) : finder.mft(f[8], f[9], f[10], f[0], f[1], f[2]);
      return id >= 0 && std::uniform_real_distribution<double>(0., 1.)(r) < chipFrame.layerAccept(its)[QEDChipFrame::layer(its, id)];
    }};
    LOG(info) << "  Layer shares: " << (its ? "ITS" : "MFT") << " corrected (" << chipFrame.layerOversample(its) << " candidates / hit)\n";
  }

  HitWriter writer;
  writer.finder = finder.ready() ? &finder : nullptr;
  writer.chip_frame = chipFrame.ready() ? &chipFrame : nullptr;
  writer.rng_chip_frame.seed(seed + 7919);
  writer.ft0_clusters = art.ft0_clusters.on ? &art.ft0_clusters : nullptr;
  writer.rng_ft0.seed(seed + 104729);
  writer.fv0_satellites = art.fv0_satellites.on ? &art.fv0_satellites : nullptr;
  writer.rng_fv0.seed(seed + 15485863);
  try {
    writer.open(art, out_dir.c_str(), prefix);
  } catch (const std::exception& e) {
    LOG(fatal) << "Error opening output files: " << e.what();
    return 3;
  }

  LOG(info) << "Simulating " << n_events << " events (chunks of " << chunk_size << ") ...\n";
  auto t0 = std::chrono::steady_clock::now();
  try {
    for (int done = 0; done < n_events; done += chunk_size) {
      const int n_chunk = std::min(chunk_size, n_events - done);
      auto events = simulate(n_chunk, art, rng, filters);
      writer.fill(events);
      LOG(info) << "  " << (done + n_chunk) << " / " << n_events << " events written\n";
    }
    writer.close();
  } catch (const std::exception& e) {
    LOG(fatal) << "Error during simulation/writing: " << e.what();
    return 3;
  }
  double elapsed =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  LOG(info) << "  Done in " << elapsed << " s  ("
            << 1000.0 * elapsed / n_events << " ms/event)\n";
  writer.print_summary(art);

  LOG(info) << "  Written:\n";
  for (const auto& det : art.sim_detectors)
    LOG(info) << "    " << out_dir << prefix << "_Hits" << det << ".root\n";

  return 0;
}
