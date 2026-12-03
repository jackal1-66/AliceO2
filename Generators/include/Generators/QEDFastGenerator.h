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

/// \brief Fast generator of QED background hits (ITS, MFT, FT0, FV0, FDD) from ONNX flow models.
///
/// The generator behind o2-generators-qed-fast-gen, usable as a library: it either writes the
/// <prefix>_Hits<DET>.root files (writeFiles) or keeps the hits of every event in memory (generate),
/// e.g. to inject them into the digitisers without files. Both paths consume the random streams in
/// the same order, so for the same configuration (models, detectors, seed, chunk size, geometry)
/// they produce identical hits.

#ifndef ALICEO2_EVENTGEN_QEDFASTGENERATOR_H_
#define ALICEO2_EVENTGEN_QEDFASTGENERATOR_H_

#include "DataFormatsFDD/Hit.h"
#include "DataFormatsFT0/HitType.h"
#include "DataFormatsFV0/Hit.h"
#include "ITSMFTSimulation/Hit.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace o2
{
namespace eventgen
{

/// QED hits of nEvents events, per detector and per event (event i = entry i of the hit files);
/// the vectors of detectors that were not generated are empty
struct QEDHitPool {
  int nEvents = 0;
  std::vector<std::vector<o2::fdd::Hit>> fdd;
  std::vector<std::vector<o2::ft0::HitType>> ft0;
  std::vector<std::vector<o2::fv0::Hit>> fv0;
  std::vector<std::vector<o2::itsmft::Hit>> its;
  std::vector<std::vector<o2::itsmft::Hit>> mft;
};

class QEDFastGenerator
{
 public:
  /// geometry value: use the geometry already in gGeoManager (e.g. the one a digitiser loaded)
  static constexpr const char* kLoadedGeometry = "gGeoManager";

  struct Config {
    std::string modelsDir = "${O2_ROOT}/share/Generators/QEDFastGen"; ///< artefact directory (environment variables are expanded)
    std::string detectors = "ALICE2";                                  ///< comma-separated detectors, a group alias (ALICE2) or "all"
    uint32_t seed = 42;                                                ///< random seed
    int threads = 1;                                                   ///< ONNX Runtime intra-op threads
    int chunk = 20000;                                                 ///< events generated per chunk (the random sequence depends on it)
    std::string geometry;                                              ///< aligned geometry file; "" = o2sim_geometry-aligned.root if present; "none"; or kLoadedGeometry
    bool chipFrame = true;                                             ///< rebuild ITS / MFT hits in the chip frame (chipframe.json, needs a geometry)
  };

  QEDFastGenerator();
  ~QEDFastGenerator();

  /// directory where the ONNX models listed in models_onnx.json are downloaded (${ALICEO2_CCDB_LOCALCACHE}/QEDFastGen/ or ./)
  static std::string onnxCacheDir();
  /// download the ONNX models listed in <modelsDir>/models_onnx.json for the configured detectors (throws on error)
  static void downloadModels(const Config& cfg);

  /// load the artefacts, the geometry and the tables (throws std::runtime_error on error)
  void init(const Config& cfg);
  bool isInitialized() const;
  /// the generated detectors, in model order
  const std::vector<std::string>& detectors() const;

  /// generate nEvents events and write <outDir><prefix>_Hits<DET>.root
  void writeFiles(int nEvents, const std::string& outDir, const std::string& prefix);
  /// generate nEvents events into pool (replaces its content)
  void generate(int nEvents, QEDHitPool& pool);

  /// per-detector statistics of everything generated so far
  void printSummary() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> mImpl;
};

} // namespace eventgen
} // namespace o2

#endif
