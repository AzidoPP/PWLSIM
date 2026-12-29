cmake_minimum_required(VERSION 3.18)
project(pwlsim_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PWLSIM_NATIVE_ARCH "Enable -march=native on GCC/Clang" ON)

set(PWLSIM_NATIVE_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/pwlsim/_native")
file(MAKE_DIRECTORY "${PWLSIM_NATIVE_OUT_DIR}")

add_library(pwlsim_core SHARED
    cpp/src/blas_lapack.cpp
    cpp/src/kernels.cpp
    cpp/src/mna.cpp
    cpp/src/config.cpp
    cpp/src/propagator.cpp
    cpp/src/tiers.cpp
    cpp/src/cache.cpp
    cpp/src/precise_flow.cpp
    cpp/src/precise_events.cpp
    cpp/src/events.cpp
    cpp/src/lcp.cpp
    cpp/src/segments.cpp
    cpp/src/sliding.cpp
    cpp/src/generators.cpp
    cpp/src/schedule.cpp
    cpp/src/discrete.cpp
    cpp/src/instant.cpp
    cpp/src/sliding_watch.cpp
    cpp/src/integrate.cpp
    cpp/src/record.cpp
    cpp/src/result.cpp
    cpp/src/result_io.cpp
    cpp/src/conserved.cpp
    cpp/src/border.cpp
    cpp/src/periodic.cpp
    cpp/src/c_api.cpp
)

target_include_directories(pwlsim_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
)

set_target_properties(pwlsim_core PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PWLSIM_NATIVE_OUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${PWLSIM_NATIVE_OUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

if(WIN32)
    set_target_properties(pwlsim_core PROPERTIES PREFIX "")
endif()

if(MSVC)
    set(PWLSIM_OPTS /O2 /EHsc /fp:precise /W3)
else()
    set(PWLSIM_OPTS
        -O3
        -Wall
        -Wextra
        -Wno-unused-parameter
        -fno-fast-math
        -ffp-contract=off   # no implicit FMA: with -march=native (AVX2 + FMA) a contracted product changes a rank decision
    )
    if(PWLSIM_NATIVE_ARCH)
        if(MINGW)
            # Windows x64 SEH ABI guarantees 16-byte stack alignment; GCC -mavx2/-march=native
            # can emit 32-byte aligned YMM spills that fault (GCC PR54412). Keep 16-byte SSE4.2
            # in our wrapper while OpenBLAS runs its own AVX2/FMA kernels internally.
            list(APPEND PWLSIM_OPTS -msse4.2)
        else()
            list(APPEND PWLSIM_OPTS -march=native)
        endif()
    endif()
endif()
target_compile_options(pwlsim_core PRIVATE ${PWLSIM_OPTS})

# build identity of the binary (pwl_build_info): compiler options and a hash of the compiled sources, regenerated at
# every build (cpp/build_info.cmake)
string(TOUPPER "${CMAKE_BUILD_TYPE}" PWLSIM_BT)
string(JOIN " " PWLSIM_FLAGS_STR -std=c++20 ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${PWLSIM_BT}} ${PWLSIM_OPTS})
string(STRIP "${PWLSIM_FLAGS_STR}" PWLSIM_FLAGS_STR)
set(PWLSIM_INFO_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${PWLSIM_INFO_DIR}")
add_custom_target(pwlsim_build_info
    COMMAND "${CMAKE_COMMAND}" -DROOT=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${PWLSIM_INFO_DIR}/pwlsim_build_info.h
            "-DFLAGS=${PWLSIM_FLAGS_STR}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cpp/build_info.cmake"
    BYPRODUCTS "${PWLSIM_INFO_DIR}/pwlsim_build_info.h"
    COMMENT "pwlsim build info")
add_dependencies(pwlsim_core pwlsim_build_info)
target_include_directories(pwlsim_core PRIVATE "${PWLSIM_INFO_DIR}")

if(NOT MSVC)
    if(MINGW)
        target_link_options(pwlsim_core PRIVATE -static-libgcc -static-libstdc++)
        target_link_libraries(pwlsim_core PRIVATE -Wl,-Bstatic -lstdc++ -lwinpthread -Wl,-Bdynamic)
    elseif(UNIX)
        target_link_libraries(pwlsim_core PRIVATE dl m)
    endif()
endif()
