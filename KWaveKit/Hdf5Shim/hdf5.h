/**
 * @file      hdf5.h (shim)
 *
 * @brief     Compile-time stand-in for the real HDF5 header, used by builds that do not
 *            link libhdf5 (the SwiftPM package). Declares only what the solver headers
 *            and KWaveCore/Hdf5Stubs.cpp reference; the stubs provide the definitions and
 *            every file-I/O path throws before any of this is exercised.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#ifndef KWAVE_HDF5_SHIM_H
#define KWAVE_HDF5_SHIM_H

#include <stdint.h>

typedef int64_t hid_t;
typedef int     herr_t;
typedef unsigned long long hsize_t;

typedef herr_t (*H5E_auto2_t)(hid_t estack, void* clientData);

#define H5I_BADID      (-1)
#define H5E_DEFAULT    ((hid_t)0)

#define H5F_ACC_RDONLY 0x0000u
#define H5F_ACC_RDWR   0x0001u
#define H5F_ACC_TRUNC  0x0002u

#define H5Eset_auto    H5Eset_auto2

#ifdef __cplusplus
extern "C" {
#endif

herr_t H5Eset_auto2(hid_t estack, H5E_auto2_t func, void* clientData);
herr_t H5open(void);
herr_t H5check_version(unsigned majnum, unsigned minnum, unsigned relnum);

#ifdef __cplusplus
}
#endif

#endif /* KWAVE_HDF5_SHIM_H */
