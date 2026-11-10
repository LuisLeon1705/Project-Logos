@echo off
rem Lanzador de Project-Logos: compila si hace falta y ejecuta el comando pedido.
rem Uso:  .\logos ayuda    .\logos descargar    .\logos entrenar    .\logos chat
pushd "%~dp0"
cargo run --release --quiet -- %*
set LOGOS_EXIT=%ERRORLEVEL%
popd
exit /b %LOGOS_EXIT%
