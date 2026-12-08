param(
    [string]$BuildDir = "build_cpp",
    [switch]$Clean,
    [switch]$Portable
)

# The MinGW-w64 tools (g++, cmake, ninja): the folder named by the environment variable PWLSIM_MINGW_BIN, else the
# key "mingw_bin" of the tool configuration (PWLSIM_TOOLS_CONFIG, else tools.local.json at the source tree root), else
# PATH.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Push-Location -LiteralPath $root
try {
    $mingw = $env:PWLSIM_MINGW_BIN
    if (-not $mingw) {
        $config = if ($env:PWLSIM_TOOLS_CONFIG) { $env:PWLSIM_TOOLS_CONFIG } else { Join-Path $root "tools.local.json" }
        if (Test-Path -LiteralPath $config) {
            $value = (Get-Content -LiteralPath $config -Raw | ConvertFrom-Json).mingw_bin
            if ($value -and -not $value.StartsWith("<")) { $mingw = $value }
        }
    }
    $origPath = $env:PATH
    if ($mingw) {
        if (-not (Test-Path -LiteralPath $mingw)) { throw "MinGW folder not found: $mingw" }
        $env:PATH = "$mingw;$origPath"
    }

    if ($Clean -and (Test-Path $BuildDir)) {
        Remove-Item -Recurse -Force $BuildDir
    }

    function Find-Tool([string]$name) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        return $null
    }
    $cmakeExe = Find-Tool "cmake.exe"
    $gxxExe = Find-Tool "g++.exe"
    $ninjaExe = Find-Tool "ninja.exe"
    if (-not $cmakeExe) { throw "cmake not found (PWLSIM_MINGW_BIN, tools.local.json mingw_bin, PATH)" }
    if (-not $gxxExe) { throw "g++ not found (PWLSIM_MINGW_BIN, tools.local.json mingw_bin, PATH)" }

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
