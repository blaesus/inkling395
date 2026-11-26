@echo off
rem Build the engine and its shaders on mss1: clang++ (LLVM, MSVC ABI) and glslc from the Vulkan SDK.
rem   build.cmd            release build into build\inkling.exe
rem   build.cmd NAME       ... into build\NAME.exe (while inkling.exe is running)
setlocal enabledelayedexpansion
cd /d %~dp0
if not defined VULKAN_SDK set VULKAN_SDK=C:\VulkanSDK\1.4.363.1
set OUT=inkling
if not "%~1"=="" set OUT=%~1
if not exist build mkdir build
if not exist build\shaders mkdir build\shaders

for %%f in (engine\shaders\*.comp) do (
  "%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.3 -O -I engine\shaders "%%f" -o build\shaders\%%~nf.spv
  if errorlevel 1 exit /b 1
)

clang++ -O2 -march=znver5 -std=c++20 -D_CRT_SECURE_NO_WARNINGS -Wall -Wno-unused-function ^
  -I engine\src -I "%VULKAN_SDK%\Include" ^
  engine\src\*.cpp -L "%VULKAN_SDK%\Lib" -lvulkan-1 -o build\%OUT%.exe
if errorlevel 1 exit /b 1
echo built build\%OUT%.exe
