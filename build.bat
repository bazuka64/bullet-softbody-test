@echo off
setlocal
echo ============================================
echo  Dakimakura Soft Body - Build Script
echo ============================================

echo [1/3] Installing Conan dependencies...
conan install . --build=missing -s build_type=Release -s compiler.cppstd=17
if errorlevel 1 ( echo Conan install failed. & exit /b 1 )

echo [2/3] Configuring CMake...
cmake -B build -DCMAKE_TOOLCHAIN_FILE=conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 ( echo CMake configure failed. & exit /b 1 )

echo [3/3] Building...
cmake --build build --config Release
if errorlevel 1 ( echo Build failed. & exit /b 1 )

echo.
echo Done!  Run:  build\Release\dakimakura.exe
endlocal
