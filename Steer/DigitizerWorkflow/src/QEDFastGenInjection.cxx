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

#include "QEDFastGenInjection.h"

#include "Generators/QEDFastGenerator.h"
#include "SimulationDataFormat/DigitizationContext.h"
#include "DetectorsBase/GeometryManager.h"
#include "SimConfig/DigiParams.h"
#include <fairlogger/Logger.h>
#include <TGeoManager.h>

#include <chrono>
#include <fstream>
#include <mutex>
#include <typeinfo>

namespace o2
{
namespace steer
{

namespace
{
struct QEDInjectionState {
  o2::eventgen::QEDFastGenerator::Config cfg;
  int nEvents = 0;
  std::once_flag once;
  o2::eventgen::QEDHitPool pool;
};

QEDInjectionState& state()
{
  static QEDInjectionState s;
  return s;
}

long rssMB()
{
  std::ifstream in("/proc/self/statm");
  long pages = 0, resident = 0;
  in >> pages >> resident;
  return resident * 4096 / (1024 * 1024);
}

void generatePool(QEDInjectionState& s)
{
  auto t0 = std::chrono::steady_clock::now();
  const long rss0 = rssMB();
  if (!gGeoManager) {
    // what BaseDPLDigitizer does for the digitisers that need a geometry
    LOG(info) << "QED fast generator: loading the digitisation geometry";
    o2::base::GeometryManager::loadGeometry(o2::conf::DigiParams::Instance().digitizationgeometry_prefix, true, true);
  }
  LOG(info) << "QED fast generator: generating " << s.nEvents << " QED events in memory (models " << s.cfg.modelsDir
            << ", seed " << s.cfg.seed << ")";
  o2::eventgen::QEDFastGenerator gen;
  gen.init(s.cfg);
  gen.generate(s.nEvents, s.pool);
  gen.printSummary();
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  LOG(info) << "QED fast generator: " << s.nEvents << " events in " << dt << " s, RSS " << rss0 << " -> " << rssMB() << " MB";
}

template <typename H>
bool copyHits(std::vector<std::vector<H>> const& events, int entry, void* hits, std::type_info const& type, o2::detectors::DetID det)
{
  if (events.empty()) {
    return false;
  }
  if (type != typeid(H)) {
    LOG(fatal) << "QED fast generator: unexpected hit type " << type.name() << " requested for " << det.getName();
  }
  *static_cast<std::vector<H>*>(hits) = events[entry % events.size()];
  return true;
}

bool provideHits(o2::detectors::DetID det, int entry, void* hits, std::type_info const& type)
{
  auto& s = state();
  std::call_once(s.once, [&s]() { generatePool(s); });
  using DetID = o2::detectors::DetID;
  switch (det) {
    case DetID::ITS:
      return copyHits(s.pool.its, entry, hits, type, det);
    case DetID::MFT:
      return copyHits(s.pool.mft, entry, hits, type, det);
    case DetID::FT0:
      return copyHits(s.pool.ft0, entry, hits, type, det);
    case DetID::FV0:
      return copyHits(s.pool.fv0, entry, hits, type, det);
    case DetID::FDD:
      return copyHits(s.pool.fdd, entry, hits, type, det);
    default:
      return false;
  }
}
} // namespace

void installQEDFastGenProvider(std::string const& modelsDir, int nEvents, uint32_t seed)
{
  auto& s = state();
  s.cfg.modelsDir = modelsDir;
  s.cfg.detectors = "ALICE2";
  s.cfg.seed = seed;
  s.cfg.threads = 1;
  s.cfg.geometry = o2::eventgen::QEDFastGenerator::kLoadedGeometry;
  s.nEvents = nEvents;
  o2::steer::DigitizationContext::setQEDHitProvider(provideHits);
  LOG(info) << "QED hits from the QED fast generator (" << nEvents << " events, seed " << seed << ", models " << modelsDir
            << "), not from QED hit files";
}

} // namespace steer
} // namespace o2
