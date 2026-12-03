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

#ifndef STEER_DIGITIZERWORKFLOW_QEDFASTGENINJECTION_H_
#define STEER_DIGITIZERWORKFLOW_QEDFASTGENINJECTION_H_

#include <cstdint>
#include <string>

namespace o2
{
namespace steer
{

/// Install the QED fast generator as the process-wide QED hit provider of DigitizationContext: the QED hits
/// (source QEDSOURCEID) are generated in memory instead of being read from <prefix>_Hits<DET>.root.
/// At the first QED request in the process, the whole pool of nEvents events is generated for all detectors of the
/// models (ITS, MFT, FT0, FV0, FDD), with the given seed and the geometry the digitiser uses (gGeoManager; loaded from
/// <DigiParams.digitizationgeometry_prefix>_geometry-aligned.root if no digitiser of the process has loaded it). With
/// the same models, number of events, seed and geometry the hits are identical to the files written by
/// o2-generators-qed-fast-gen -n nEvents -s seed -j 1.
void installQEDFastGenProvider(std::string const& modelsDir, int nEvents, uint32_t seed);

} // namespace steer
} // namespace o2

#endif
