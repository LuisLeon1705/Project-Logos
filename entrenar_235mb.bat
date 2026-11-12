@echo off
rem ==========================================================================
rem  Project-Logos: entrena el cerebro completo (235 MB, semilla 1) y lo evalua.
rem  Dura unas 2 h 20 min (8 nucleos, ~9 GB de RAM, ~18 GB libres en disco).
rem  - Guarda checkpoints\logos_brain.bin cada 10 minutos.
rem  - Ctrl+C guarda lo aprendido. Para seguir despues: .\logos entrenar --bytes N
rem    (N = 235000000 menos los bytes que muestre .\logos estado).
rem  - Al final deja la evaluacion en checkpoints\evaluacion_235mb.txt
rem ==========================================================================
chcp 65001 >nul
pushd "%~dp0"

if exist checkpoints\logos_brain.bin (
  echo Ya hay un cerebro en checkpoints\logos_brain.bin.
  echo Este script entrena uno nuevo desde cero y lo sustituye.
  choice /C SN /M "Seguir"
  if errorlevel 2 goto fin
)

echo Inicio del entrenamiento: %date% %time%
call logos.cmd entrenar --desde-cero --bytes 235000000 --semilla 1 --telemetria 20000000
if errorlevel 1 goto error
echo Fin del entrenamiento: %date% %time%

echo Evaluando (unos 10 minutos)...
call logos.cmd evaluar --muestras 30 --semilla 1 > checkpoints\evaluacion_235mb.txt 2>&1
type checkpoints\evaluacion_235mb.txt
echo.
echo Evaluacion guardada en checkpoints\evaluacion_235mb.txt
goto fin

:error
echo El entrenamiento termino con un error (mira los mensajes de arriba).

:fin
popd
pause
