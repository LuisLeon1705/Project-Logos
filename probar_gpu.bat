@echo off
rem ==========================================================================
rem  Project-Logos: prueba del prototipo de GPU (RTX 3070, CUDA 13.2).
rem  1. Compila con la feature gpu (la primera vez tarda 20-30 min por LTO).
rem  2. Test de equivalencia: 12 pasos con 1 flujo en la GPU frente a la CPU.
rem  3. Velocidad con 1 a 4096 flujos, en FP32 y con tensor cores (TF32).
rem  4. Efecto de entrenar con 64 y 256 flujos en paralelo en el BPB (CPU, 20 MB).
rem  Todo dura 1.5-2.5 h. El resumen queda en checkpoints\prueba_gpu.txt
rem  Conviene no usar el ordenador mientras mide: otros procesos falsean los tiempos.
rem ==========================================================================
chcp 65001 >nul
pushd "%~dp0"
set CARGO_TARGET_DIR=target-gpu
set OUT=checkpoints\prueba_gpu.txt
if not exist checkpoints mkdir checkpoints
echo Prueba de GPU: %date% %time% > %OUT%

echo [1/4] Compilando con GPU...
cargo build --release --features gpu
if errorlevel 1 goto error

echo [2/4] Test de equivalencia GPU frente a CPU...
echo. >> %OUT%
echo === 2. TEST DE EQUIVALENCIA (1 flujo, 12 pasos) === >> %OUT%
cargo test --release --features gpu gpu:: >> %OUT% 2>&1

echo [3/4] Velocidad (FP32 y TF32)...
echo. >> %OUT%
echo === 3a. VELOCIDAD, GEMM EN FP32 (con el cerebro real para la parte CPU) === >> %OUT%
target-gpu\release\logos.exe medir-gpu >> %OUT% 2>&1
echo. >> %OUT%
echo === 3b. VELOCIDAD, GEMM EN TF32 (tensor cores; la parte CPU aqui no cuenta) === >> %OUT%
target-gpu\release\logos.exe medir-gpu --tf32 --cerebro checkpoints\no_existe.bin >> %OUT% 2>&1

echo [4/4] BPB con 64 y 256 flujos en paralelo (CPU, 20 MB cada uno)...
for %%B in (64 256) do (
  echo. >> %OUT%
  echo === 4. ENTRENAMIENTO CON %%B FLUJOS, rondas de 1 KB ^(referencia con 8: 1.573 / 1.775, cierre 36 por ciento, F1 0.036^) === >> %OUT%
  echo Entrenando con %%B flujos ^(unos 25-35 min; el progreso sale aqui debajo^)...
  target-gpu\release\logos.exe entrenar --desde-cero --bytes 20000000 --semilla 1 --hilos %%B --ronda 1 --telemetria 2000000 --cerebro checkpoints\prueba_lote_%%B.bin
  echo Evaluando ^(unos 8 min^)...
  target-gpu\release\logos.exe evaluar --muestras 60 --semilla 1 --cerebro checkpoints\prueba_lote_%%B.bin >> %OUT% 2>&1
  del checkpoints\prueba_lote_%%B.bin checkpoints\prueba_lote_%%B.progreso.json 2>nul
)

echo.
echo Terminado: %date% %time% >> %OUT%
echo Listo. Resumen en %OUT%
goto fin

:error
echo La compilacion con GPU fallo (mira los mensajes de arriba).
echo La compilacion con GPU fallo. >> %OUT%

:fin
popd
pause
