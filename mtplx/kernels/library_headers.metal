// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of library_headers.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _METAL_31_REMOVE_ADDRSPACE_PRE
#if !defined(__METAL_VERSION__) || __METAL_VERSION__ < 320
#ifndef MTPLX_METAL31_REMOVE_ADDRSPACE_POLYFILL
#define MTPLX_METAL31_REMOVE_ADDRSPACE_POLYFILL
namespace mtplx_metal31_compat {
template <typename T> struct remove_addrspace { using type = T; };
template <typename T> struct remove_addrspace<device T> { using type = T; };
template <typename T> struct remove_addrspace<constant T> { using type = T; };
template <typename T> struct remove_addrspace<threadgroup T> { using type = T; };
template <typename T> using remove_addrspace_t = typename remove_addrspace<T>::type;
}
#endif
#define MTPLX_METAL_REMOVE_ADDRSPACE_T ::mtplx_metal31_compat::remove_addrspace_t
#else
#define MTPLX_METAL_REMOVE_ADDRSPACE_T ::metal::remove_addrspace_t
#endif
// END _METAL_31_REMOVE_ADDRSPACE_PRE
