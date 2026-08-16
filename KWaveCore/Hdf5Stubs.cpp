/**
 * @file      Hdf5Stubs.cpp
 *
 * @brief     Link stubs for app builds that do not ship libhdf5 (the iPad app). The solver
 *            sources still compile against the real hdf5.h / Hdf5File.h headers; every
 *            file-I/O entry point either throws (Hdf5File methods - unreachable in session
 *            embeddings) or no-ops (the few raw H5 calls sprinkled outside Hdf5File.cpp).
 *
 *            Compiled ONLY by targets that exclude Hdf5/Hdf5File.cpp, Hdf5FileHeader.cpp
 *            and do not link libhdf5.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <stdexcept>

#include <Hdf5/Hdf5File.h>
#include <Hdf5/Hdf5FileHeader.h>

namespace
{
  [[noreturn]] void noHdf5()
  {
    throw std::runtime_error("HDF5 file I/O is not available in this build (KWaveViz app).");
  }
}

//--------------------------------------------------------------------------------------------------------------------//
// Raw libhdf5 entry points referenced outside Hdf5File.cpp (solver constructor).
//--------------------------------------------------------------------------------------------------------------------//

extern "C"
{
  herr_t H5Eset_auto2(hid_t, H5E_auto2_t, void*) { return 0; }
  herr_t H5open(void)                            { return 0; }
  // H5check_version is invoked by the H5CHECK macro embedded in H5E_DEFAULT etc.
  herr_t H5check_version(unsigned, unsigned, unsigned) { return 0; }
}

//--------------------------------------------------------------------------------------------------------------------//
// Hdf5File - every method throws; constructors/destructor are inert (an unopened file is
// a legitimate, never-used member of Parameters).
//--------------------------------------------------------------------------------------------------------------------//

Hdf5File::Hdf5File() : mFile(H5I_BADID), mFileName("") {}
Hdf5File::~Hdf5File() {}

void   Hdf5File::create(const std::string&, const unsigned int)                 { noHdf5(); }
void   Hdf5File::open(const std::string&, const unsigned int)                   { noHdf5(); }
bool   Hdf5File::canAccess(const std::string&)                            { return false; }
void   Hdf5File::close()                                                  { /* inert */ }

hid_t  Hdf5File::openGroup(const hid_t, const MatrixName&)                            { noHdf5(); }
hid_t  Hdf5File::createGroup(const hid_t, const MatrixName&)                          { noHdf5(); }
void   Hdf5File::closeGroup(const hid_t)                                        { /* inert */ }

hid_t  Hdf5File::openDataset(const hid_t, const MatrixName&)                          { noHdf5(); }
hid_t  Hdf5File::createDataset(const hid_t, const MatrixName&, const DimensionSizes&, const DimensionSizes&,
                               const MatrixDataType, const size_t)                    { noHdf5(); }
void   Hdf5File::closeDataset(const hid_t)                                      { /* inert */ }

template<class T>
void Hdf5File::writeHyperSlab(const hid_t, const DimensionSizes&, const DimensionSizes&, const T*) { noHdf5(); }
template void Hdf5File::writeHyperSlab<float>(const hid_t, const DimensionSizes&, const DimensionSizes&, const float*);
template void Hdf5File::writeHyperSlab<size_t>(const hid_t, const DimensionSizes&, const DimensionSizes&, const size_t*);

void Hdf5File::writeCuboidToHyperSlab(const hid_t, const DimensionSizes&, const DimensionSizes&,
                                      const DimensionSizes&, const DimensionSizes&, const float*) { noHdf5(); }

template<class T> void Hdf5File::writeScalarValue(const hid_t, const MatrixName&, const T)  { noHdf5(); }
template void Hdf5File::writeScalarValue<float>(const hid_t, const MatrixName&, const float);
template void Hdf5File::writeScalarValue<size_t>(const hid_t, const MatrixName&, const size_t);

template<class T> void Hdf5File::readScalarValue(const hid_t, const MatrixName&, T&)  { noHdf5(); }
template void Hdf5File::readScalarValue<float>(const hid_t, const MatrixName&, float&);
template void Hdf5File::readScalarValue<size_t>(const hid_t, const MatrixName&, size_t&);

template<class T>
void Hdf5File::readCompleteDataset(const hid_t, const MatrixName&, const DimensionSizes&, T*) { noHdf5(); }
template void Hdf5File::readCompleteDataset<float>(const hid_t, const MatrixName&, const DimensionSizes&, float*);
template void Hdf5File::readCompleteDataset<size_t>(const hid_t, const MatrixName&, const DimensionSizes&, size_t*);

DimensionSizes Hdf5File::getDatasetDimensionSizes(const hid_t, const MatrixName&)     { noHdf5(); }
size_t Hdf5File::getDatasetSize(const hid_t, const MatrixName&)                       { noHdf5(); }

void Hdf5File::writeMatrixDataType(const hid_t, const MatrixName&, const MatrixDataType&)     { noHdf5(); }
void Hdf5File::writeMatrixDomainType(const hid_t, const MatrixName&, const MatrixDomainType&) { noHdf5(); }
Hdf5File::MatrixDataType   Hdf5File::readMatrixDataType(const hid_t, const MatrixName&)       { noHdf5(); }
Hdf5File::MatrixDomainType Hdf5File::readMatrixDomainType(const hid_t, const MatrixName&)     { noHdf5(); }

//--------------------------------------------------------------------------------------------------------------------//
// Hdf5FileHeader - constructors/destructor inert, I/O throws, in-memory setters no-op.
//--------------------------------------------------------------------------------------------------------------------//

Hdf5FileHeader::Hdf5FileHeader() : mHeaderValues() {}
Hdf5FileHeader::Hdf5FileHeader(const Hdf5FileHeader& src) : mHeaderValues(src.mHeaderValues) {}
Hdf5FileHeader::~Hdf5FileHeader() {}

void Hdf5FileHeader::readHeaderFromInputFile(Hdf5File&)       { noHdf5(); }
void Hdf5FileHeader::readHeaderFromOutputFile(Hdf5File&)      { noHdf5(); }
void Hdf5FileHeader::readHeaderFromCheckpointFile(Hdf5File&)  { noHdf5(); }
void Hdf5FileHeader::writeHeaderToOutputFile(Hdf5File&)       { noHdf5(); }
void Hdf5FileHeader::writeHeaderToCheckpointFile(Hdf5File&)   { noHdf5(); }

bool Hdf5FileHeader::checkFileVersion()                       { return false; }
Hdf5FileHeader::FileVersion Hdf5FileHeader::getFileVersion()  { return FileVersion::kVersionUnknown; }
Hdf5FileHeader::FileType    Hdf5FileHeader::getFileType()     { return FileType::kUnknown; }
void Hdf5FileHeader::setFileType(const Hdf5FileHeader::FileType) {}
std::string Hdf5FileHeader::getFileVersionName()              { return ""; }
std::string Hdf5FileHeader::getCurrentFileVersionName()       { return ""; }

void Hdf5FileHeader::setCodeName(const std::string&)          {}
void Hdf5FileHeader::setActualCreationTime()                  {}
void Hdf5FileHeader::setMajorFileVersion()                    {}
void Hdf5FileHeader::setMinorFileVersion()                    {}
void Hdf5FileHeader::setHostInfo()                            {}
void Hdf5FileHeader::setMemoryConsumption(size_t)             {}
void Hdf5FileHeader::setExecutionTimes(double, double, double, double, double) {}
void Hdf5FileHeader::getExecutionTimes(double&, double&, double&, double&, double&) {}
void Hdf5FileHeader::setNumberOfCores()                       {}
