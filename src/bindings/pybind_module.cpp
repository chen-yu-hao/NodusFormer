// Python bindings for ferminet_cpp (pybind11). All heavy CPU & CUDA calls release the GIL.
#include "bindings_common.hpp"

#include <cstring>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#if defined(__linux__) && defined(FERMINET_USE_MKL)
#include <link.h>
#endif

#include "ferminet/core/parallel.hpp"
#ifdef FERMINET_HAS_CUDA_TRAIN
#include "ferminet/cuda/runtime.hpp"
#endif

namespace py = pybind11;

PYBIND11_MODULE(ferminet_cpp, m) {
#if defined(__linux__) && defined(FERMINET_USE_MKL)
  // Python imports extension modules with RTLD_LOCAL, which prevents system Intel MKL
  // (`libmkl_core.so`) from resolving symbols when it dynamically `dlopen()`s ISA kernels
  // (`libmkl_def.so` / `libmkl_avx512.so`). Promote already-mapped MKL DSOs to RTLD_GLOBAL.
  ::dl_iterate_phdr(
      [](struct dl_phdr_info* info, std::size_t, void*) -> int {
        if (info->dlpi_name != nullptr && std::strstr(info->dlpi_name, "libmkl_") != nullptr) {
          ::dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD | RTLD_GLOBAL);
        }
        return 0;
      },
      nullptr);
  for (const char* soname : {"libmkl_core.so.2", "libmkl_gnu_thread.so.2",
                             "libmkl_sequential.so.2", "libmkl_intel_lp64.so.2",
                             "libmkl_core.so", "libmkl_gnu_thread.so",
                             "libmkl_sequential.so", "libmkl_intel_lp64.so"}) {
    (void)dlopen(soname, RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL);
  }
#endif
  m.doc() = "ferminet_cpp: high-performance C++/CUDA FermiNet & Psiformer VMC";
  m.def("max_threads", &ferminet::core::max_threads, "Number of OpenMP walker threads");
#ifdef FERMINET_HAS_CUDA_TRAIN
  m.def("has_cuda_support", []() { return true; }, "Whether ferminet_cpp was built with CUDA support");
  m.def("cuda_device_count", &ferminet::cuda::device_count, "Number of visible CUDA GPUs");
  m.def("cuda_device_name", [](int dev) { return ferminet::cuda::query_device_props(dev).name; },
        py::arg("device_id") = 0);
#else
  m.def("has_cuda_support", []() { return false; }, "Whether ferminet_cpp was built with CUDA support");
  m.def("cuda_device_count", []() { return 0; }, "Number of visible CUDA GPUs");
#endif

  ferminet::bindings::bind_system_config(m);
  ferminet::bindings::bind_wavefunctions(m);
  ferminet::bindings::bind_hamiltonian_fde(m);
  ferminet::bindings::bind_excited_relativistic(m);
  ferminet::bindings::bind_opt_train_cpu(m);
  ferminet::bindings::bind_cuda_wf(m);
  ferminet::bindings::bind_cuda_ham_opt(m);
  ferminet::bindings::bind_cuda_trainer(m);
}
