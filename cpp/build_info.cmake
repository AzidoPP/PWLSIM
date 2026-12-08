# Write pwlsim_build_info.h (provenance of the binary, read by c_api.cpp pwl_build_info) at every build:
#   PWLSIM_BUILD_FLAGS   the compiler options of the core
#   PWLSIM_BUILD_SOURCES sha256 over the lines "<sha256 of file>  <relative path>\n" of cpp/src/*.cpp and
#                        cpp/include/pwlsim/*.h*, sorted by path (same rule as build.sh)
# The header is rewritten only when its content changes (then c_api.cpp recompiles).
# usage: cmake -DROOT=<source dir> -DOUT=<header> -DFLAGS=<options> -P build_info.cmake
file(GLOB srcs RELATIVE "${ROOT}" "${ROOT}/cpp/src/*.cpp" "${ROOT}/cpp/include/pwlsim/*.h"
     "${ROOT}/cpp/include/pwlsim/*.hpp")
list(SORT srcs)
set(lines "")
foreach(f IN LISTS srcs)
    file(SHA256 "${ROOT}/${f}" h)
    string(APPEND lines "${h}  ${f}\n")
endforeach()
string(SHA256 digest "${lines}")
set(content "#define PWLSIM_BUILD_FLAGS \"${FLAGS}\"\n#define PWLSIM_BUILD_SOURCES \"${digest}\"\n")
set(old "")
if(EXISTS "${OUT}")
    file(READ "${OUT}" old)
endif()
if(NOT old STREQUAL content)
    file(WRITE "${OUT}" "${content}")
endif()
