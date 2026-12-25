# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

mochi_add_static_library(mochi_core)
if (NOT WIN32)
    mochi_set_hidden_symbol_visibility(mochi_core)
    set_target_properties(mochi_core PROPERTIES VISIBILITY_INLINES_HIDDEN ON)
endif ()

target_compile_definitions(mochi_core PUBLIC "MOCHI_CORE_STATIC_LINKING=1")
target_compile_definitions(mochi_core PUBLIC "MOCHI_INTERNAL=0")

# jemalloc could cause an allocation issue, for which a workaround is in
# <mochi_core/memory/allocator_inl.h>. This enables the workaround without
# side effects.
target_compile_definitions(mochi_core PUBLIC "MOCHI_PMR_ENABLE_JEMALLOC_COMPATIBILITY=1")

if (MOCHI_WARN_IF_NOT_OPTIMIZED)
    target_compile_definitions(mochi_core PRIVATE "MOCHI_WARN_IF_NOT_OPTIMIZED=1")
endif ()

target_link_libraries(mochi_core PUBLIC marl)
target_link_libraries(mochi_core PUBLIC picojson simple_reflection)

# Permissive mesh-file parser: OBJ via tiny_obj_loader.
target_link_libraries(mochi_core PUBLIC tiny_obj_loader)

# Permissive mesh-file parser: PLY via happly (header-only).
target_link_libraries(mochi_core PUBLIC happly)

if (ACCELERATE_LIBRARY)
    target_compile_definitions(mochi_core PUBLIC "MOCHI_USE_MATH_ACCELERATION=1")
    target_link_libraries(mochi_core PUBLIC ${ACCELERATE_LIBRARY})
endif ()

# Added by superdex-cuda: builds the CUDA sources under src/linear_algebra/cuda, upstream's and the fused
# conjugate gradient. Tried on Linux x86-64 with GCC 13 and CUDA 12.8.
if (MOCHI_USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(mochi_core PUBLIC "MOCHI_USE_CUDA=1")
    target_link_libraries(mochi_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cusparse CUDA::cusolver)

    # The host options of MOCHI_COMPILE_OPTIONS do not suit nvcc, so device files are targets of their
    # own. The Mochi headers they include need the instruction sets of the host build.
    set(_mochi_cu_host_flags)
    if (MOCHI_ARCH_X64 AND NOT MSVC)
        set(_mochi_cu_host_flags "-mbmi2,-mlzcnt,-mpclmul,-mfma,-mf16c")
        if (MOCHI_USE_AVX512)
            string(APPEND _mochi_cu_host_flags ",-mavx512f,-mavx512cd,-mavx512bw,-mavx512dq,-mavx512vl")
        else ()
            string(APPEND _mochi_cu_host_flags ",-mavx2")
        endif ()
    endif ()
    function (_mochi_add_cuda_objects target_name into)
        add_library(${target_name} OBJECT ${ARGN})
        set_target_properties(${target_name} PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON CUDA_VISIBILITY_PRESET hidden)
        target_include_directories(${target_name} PRIVATE $<TARGET_PROPERTY:mochi_core,INCLUDE_DIRECTORIES>)
        target_compile_definitions(${target_name} PRIVATE $<TARGET_PROPERTY:mochi_core,COMPILE_DEFINITIONS>)
        if (_mochi_cu_host_flags)
            target_compile_options(${target_name} PRIVATE "SHELL:-Xcompiler ${_mochi_cu_host_flags}")
        endif ()
        target_compile_options(${target_name} PRIVATE --extended-lambda -w)
        target_sources(${into} PRIVATE $<TARGET_OBJECTS:${target_name}>)
    endfunction ()

    file(GLOB_RECURSE _mochi_cu_srcs "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")
    _mochi_add_cuda_objects(mochi_core_cuda mochi_core ${_mochi_cu_srcs})

    # The unit tests of the CUDA code have device files as well, which mochi_add_executable does not pick up.
    if (TARGET mochi_core_test)
        file(GLOB_RECURSE _mochi_cu_test_srcs "${CMAKE_CURRENT_SOURCE_DIR}/test/*.cu")
        if (_mochi_cu_test_srcs)
            _mochi_add_cuda_objects(mochi_core_test_cuda mochi_core_test ${_mochi_cu_test_srcs})
        endif ()
    endif ()
endif ()

if (MOCHI_USE_EIGEN)
    target_compile_definitions(mochi_core PUBLIC "MOCHI_USE_EIGEN=1")
    target_link_libraries(mochi_core PUBLIC Eigen3::Eigen)
endif ()

if (MOCHI_USE_HDF5)
    target_compile_definitions(mochi_core PUBLIC "MOCHI_USE_HDF5=1")
    if (MOCHI_BUILD_SHARED AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_definitions(mochi_core PUBLIC "MOCHI_HDF5_LOCAL_VISIBILITY=1")
    endif ()
    target_link_libraries(mochi_core PUBLIC HDF5::HDF5 zlibstatic)
    add_dependencies(mochi_core zlibstatic)
endif ()

if (MOCHI_USE_TRACY)
    target_compile_definitions(mochi_core PUBLIC "MOCHI_USE_TRACY=1" "MOCHI_PROFILE_ENABLE=1")
    target_link_libraries(mochi_core PUBLIC TracyClient)
endif ()

if (WIN32)
    target_link_libraries(mochi_core PUBLIC ws2_32)
endif ()

if (MOCHI_USE_DOUBLE_PRECISION)
    target_compile_definitions(mochi_core PUBLIC "MOCHI_USE_DOUBLE_PRECISION=1")
endif ()
