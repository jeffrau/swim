#pragma once

// The browser runs one serial solver per dedicated Web Worker. Emscripten
// ignores the OpenMP pragmas in this build. Keep the runtime queries serial too.
#ifndef __EMSCRIPTEN__
#error "The serial OpenMP shim is only for the WebAssembly build"
#endif
inline int omp_get_thread_num() { return 0; }
inline int omp_get_num_threads() { return 1; }
inline int omp_in_parallel() { return 0; }
inline void omp_set_num_threads(int) {}
