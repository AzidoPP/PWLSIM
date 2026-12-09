#!/bin/sh
# Build the pwlsim C++ core on Linux with g++ only (no CMake / make / ninja needed).
#
#   ./build.sh                 portable x86-64 build -> src/pwlsim/_native/libpwlsim_core.so
#   ./build.sh --native        add -march=native (only for the machine type it is built on)
#   ./build.sh -j 4            compile up to 4 files at once (default 1)
#   ./build.sh --clean         remove the object folder first
#   ./build.sh --sanitize      AddressSanitizer + UndefinedBehaviorSanitizer build (-O1 -g; run Python with
#                              LD_PRELOAD=$(g++ -print-file-name=libasan.so) and ASAN_OPTIONS=detect_leaks=0)
#   CXX=g++-13 ./build.sh      another compiler (default g++; GCC >= 11 for C++20 + floating to_chars)
#   NICE="nice -n 19" ./build.sh   run the compiler under nice
#
# The library binds BLAS / LAPACK at run time from the OpenBLAS that NumPy loaded (dlopen; no -lopenblas) and uses
# GCC __float128 arithmetic (libgcc; no libquadmath functions).  Windows: build.ps1 (CMake + MinGW).
set -eu

ROOT=$(cd "$(dirname "$0")" && pwd)
CXX=${CXX:-g++}
NICE=${NICE:-}
ARCH=portable
JOBS=1
CLEAN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --native) ARCH=native ;;
        --portable) ARCH=portable ;;
        --sanitize) ARCH=sanitize ;;
        -j) JOBS=$2; shift ;;
        -j*) JOBS=${1#-j} ;;
        --clean) CLEAN=1 ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "build.sh: unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

OBJ="$ROOT/build_sh/$ARCH"
OUT="$ROOT/src/pwlsim/_native"
[ "$CLEAN" = 1 ] && rm -rf "$OBJ"
mkdir -p "$OBJ" "$OUT"

FLAGS="-std=c++20 -O3 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -fno-fast-math -ffp-contract=off"
if [ "$ARCH" = native ]; then FLAGS="$FLAGS -march=native"; fi
SAN=""
if [ "$ARCH" = sanitize ]; then
    SAN="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined"
    FLAGS="$(echo "$FLAGS" | sed 's/-O3/-O1 -g/') $SAN"
fi
# build identity of the binary (pwl_build_info, same rule as cpp/build_info.cmake): the options above and sha256 over
# "<sha256 of file>  <relative path>" lines of the compiled sources, sorted by path; c_api recompiles when it changes
SOURCES=$(cd "$ROOT" && ls cpp/src/*.cpp cpp/include/pwlsim/*.h cpp/include/pwlsim/*.hpp | LC_ALL=C sort |
    while read -r f; do printf '%s  %s\n' "$(sha256sum < "$f" | cut -c1-64)" "$f"; done | sha256sum | cut -c1-64)
INFO="$OBJ/pwlsim_build_info.h"
printf '#define PWLSIM_BUILD_FLAGS "%s"\n#define PWLSIM_BUILD_SOURCES "%s"\n' "$FLAGS" "$SOURCES" > "$INFO.tmp"
if cmp -s "$INFO.tmp" "$INFO"; then rm -f "$INFO.tmp"; else mv -f "$INFO.tmp" "$INFO"; rm -f "$OBJ/c_api.o"; fi
FLAGS="$FLAGS -Wall -Wextra -Wno-unused-parameter -I$ROOT/cpp/include -I$OBJ"

SRCS=$(cd "$ROOT/cpp/src" && ls *.cpp | sed 's/\.cpp$//' | LC_ALL=C sort | xargs)     # every source of cpp/src
echo "build.sh: $($CXX --version | head -n 1); arch=$ARCH; jobs=$JOBS"

# recompile a source when it or any header is newer than its object
newest_header=$(ls -t "$ROOT"/cpp/include/pwlsim/*.hpp "$ROOT"/cpp/include/pwlsim/*.h | head -n 1)
todo=""
for s in $SRCS; do
    src="$ROOT/cpp/src/$s.cpp"; obj="$OBJ/$s.o"
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ "$newest_header" -nt "$obj" ]; then
        todo="$todo $s"
    fi
done

if [ -n "$todo" ]; then
    export CXX FLAGS ROOT OBJ NICE
    # shellcheck disable=SC2086
    printf '%s\n' $todo | xargs -P "$JOBS" -I{} sh -c \
        'echo "  CXX {}.cpp"; $NICE $CXX $FLAGS -c "$ROOT/cpp/src/{}.cpp" -o "$OBJ/{}.o"'
fi

objs=""
for s in $SRCS; do objs="$objs $OBJ/$s.o"; done
echo "  LD  libpwlsim_core.so"
# shellcheck disable=SC2086
$NICE $CXX -shared $SAN -o "$OUT/libpwlsim_core.so.tmp" $objs -Wl,--no-undefined -Wl,-soname,libpwlsim_core.so -ldl -lm
mv -f "$OUT/libpwlsim_core.so.tmp" "$OUT/libpwlsim_core.so"
echo "build.sh: $OUT/libpwlsim_core.so"
