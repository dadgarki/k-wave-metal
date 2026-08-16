/**
 * @file      MetalUtils.h
 *
 * @brief     Small helpers for working with metal-cpp: error checking, string conversion and
 *            an autorelease pool RAII guard. Metal replacement for CudaUtils.cuh's host part
 *            and Logger's cudaError checkErrors specialization.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#ifndef METAL_UTILS_H
#define METAL_UTILS_H

#include <stdexcept>
#include <string>

#include <Foundation/Foundation.hpp>

/**
 * @brief  Convert an NS::String to std::string (empty string for nullptr).
 */
inline std::string toStdString(const NS::String* string)
{
  return (string) ? std::string(string->utf8String()) : std::string();
}

/**
 * @brief Throw a std::runtime_error built from a message prefix and an NS::Error.
 * @param [in] message - What failed.
 * @param [in] error   - Metal/Foundation error object, may be nullptr.
 * @throw std::runtime_error always.
 */
[[noreturn]] inline void throwMetalError(const std::string& message,
                                         const NS::Error*   error)
{
  std::string description = (error) ? toStdString(error->localizedDescription()) : "unknown error";
  throw std::runtime_error(message + ": " + description);
}

/**
 * @class ScopedAutoreleasePool
 * @brief RAII guard creating an autorelease pool for the current scope. Used once per
 *        simulation time step so autoreleased Metal objects do not accumulate.
 */
class ScopedAutoreleasePool
{
  public:
    ScopedAutoreleasePool() : mPool(NS::AutoreleasePool::alloc()->init()) {}
    ~ScopedAutoreleasePool() { mPool->release(); }

    ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
    ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;

  private:
    NS::AutoreleasePool* mPool;
};// end of ScopedAutoreleasePool

#endif /* METAL_UTILS_H */
