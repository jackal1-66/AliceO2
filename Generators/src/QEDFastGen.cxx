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
/// \brief Standalone generator for QED processes using a fast simulation approach based on ONNX models:
///        writes <prefix>_Hits<DET>.root with the generator of Generators/QEDFastGenerator.h

#include "Generators/QEDFastGenerator.h"

#include <fairlogger/Logger.h>
#include <boost/program_options.hpp>

#include <algorithm>
#include <chrono>
#include <exception>
#include <iostream>
#include <string>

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

  o2::eventgen::QEDFastGenerator::Config cfg;
  cfg.modelsDir = vm["models-dir"].as<std::string>();
  cfg.detectors = vm["detectors"].as<std::string>();
  cfg.seed = vm["seed"].as<uint32_t>();
  cfg.threads = std::max(1, vm["threads"].as<int>());
  cfg.chunk = std::max(1, vm["chunk"].as<int>());
  cfg.geometry = vm["geometry"].as<std::string>();
  cfg.chipFrame = !vm.count("no-chip-frame");
  const int n_events = download_only ? 0 : vm["nevents"].as<int>();
  const std::string out_dir = vm["output-dir"].as<std::string>();
  const std::string prefix = vm["prefix"].as<std::string>();
  const std::string onnx_dir = o2::eventgen::QEDFastGenerator::onnxCacheDir();

  LOG(info) << "qedFastSimCFM - QED Conditional Flow Matching to AliceO2 Hits\n"
            << "  models_dir : " << cfg.modelsDir << '\n'
            << "  onnx_cache : " << onnx_dir << '\n'
            << "  n_events   : " << n_events << '\n'
            << "  output_dir : " << out_dir << '\n'
            << "  prefix     : " << prefix << '\n'
            << "  seed       : " << cfg.seed << '\n'
            << "  threads    : " << cfg.threads << '\n'
            << "  chunk      : " << cfg.chunk << '\n'
            << "  detectors  : " << cfg.detectors << "\n\n";

  // Download ONNX models if models_onnx.json specifies alien:// or ccdb:// paths
  try {
    o2::eventgen::QEDFastGenerator::downloadModels(cfg);
  } catch (const std::exception& e) {
    LOG(fatal) << "Error downloading models: " << e.what();
    return 2;
  }

  if (download_only) {
    // dedicated download step (e.g. the O2DPG qedmodeldownload task)
    LOG(info) << "Models available in " << onnx_dir << " (detectors " << cfg.detectors << ")\n";
    return 0;
  }

  o2::eventgen::QEDFastGenerator gen;
  try {
    gen.init(cfg);
  } catch (const std::exception& e) {
    LOG(fatal) << "Error loading artefacts / geometry: " << e.what();
    return 2;
  }

  auto t0 = std::chrono::steady_clock::now();
  try {
    gen.writeFiles(n_events, out_dir, prefix);
  } catch (const std::exception& e) {
    LOG(fatal) << "Error during simulation/writing: " << e.what();
    return 3;
  }
  double elapsed =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  LOG(info) << "  Done in " << elapsed << " s  ("
            << 1000.0 * elapsed / n_events << " ms/event)\n";
  gen.printSummary();

  LOG(info) << "  Written:\n";
  for (const auto& det : gen.detectors())
    LOG(info) << "    " << out_dir << (out_dir.empty() || out_dir.back() == '/' ? "" : "/") << prefix << "_Hits" << det << ".root\n";

  return 0;
}
