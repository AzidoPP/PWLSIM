param(
    [string]$BuildDir = "build_cpp",
    [switch]$Clean,
    [switch]$Portable
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $mingw64 = "D:\apps\mingw64\bin"
    $origPath = $env:PATH
    if (Test-Path $mingw64) {
        $env:PATH = "$mingw64;$origPath"
    }

    if ($Clean -and (Test-Path $BuildDir)) {
        Remove-Item -Recurse -Force $BuildDir
    }

    $cmakeExe = if (Test-Path "$mingw64\cmake.exe") { "$mingw64\cmake.exe" } else { "cmake" }
    $gccExe = if (Test-Path "$mingw64\gcc.exe") { "$mingw64\gcc.exe" } else { "gcc" }
    $gxxExe = if (Test-Path "$mingw64\g++.exe") { "$mingw64\g++.exe" } else { "g++" }
    $ninjaExe = if (Test-Path "$mingw64\ninja.exe") { "$mingw64\ninja.exe" } else { $null }

    $cfgArgs = @(
        "-S", ".",
        "-B", $BuildDir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_COMPILER=$gxxExe"
    )
    if ($ninjaExe) {
        $cfgArgs += @("-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=$ninjaExe")
    }
    if ($Portable) {
        $cfgArgs += "-DPWLSIM_NATIVE_ARCH=OFF"
    } else {
        $cfgArgs += "-DPWLSIM_NATIVE_ARCH=ON"
    }

    & $cmakeExe @cfgArgs
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

    & $cmakeExe --build $BuildDir --parallel
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }
} finally {
    if ($origPath) { $env:PATH = $origPath }
    Pop-Location
}
