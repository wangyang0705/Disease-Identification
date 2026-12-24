@echo off
setlocal
if not defined MURAL_GPU_PYTHON set "MURAL_GPU_PYTHON=D:\Anaconda3\envs\sam3\python.exe"
if not exist "%MURAL_GPU_PYTHON%" (
    echo Set MURAL_GPU_PYTHON to your CUDA-enabled python.exe.
    exit /b 1
)
pushd "%~dp0"
rem Load the environment's CUDA torch first, and allow user-site dependencies such as Hydra.
if /i "%~1"=="-m" (
    "%MURAL_GPU_PYTHON%" -s -B -c "import runpy,site,sys; sys.path.append(site.getusersitepackages()); del sys.argv[:2]; runpy.run_module(sys.argv[0],run_name='__main__',alter_sys=True)" %*
) else (
    "%MURAL_GPU_PYTHON%" -s -B -c "import runpy,site,sys; sys.path.append(site.getusersitepackages()); runpy.run_module('main',run_name='__main__',alter_sys=True)" %*
)
set "mural_status=%ERRORLEVEL%"
popd
exit /b %mural_status%
