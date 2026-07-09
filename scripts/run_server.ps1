param(
    [int]$Port = 8092,
    [string]$PythonExe = "",
    [string]$CondaEnv = $env:CKM_SIONNA_CONDA_ENV,
    [switch]$NoRestart
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Load-LocalEnv {
    foreach ($name in @(".env.local", ".env")) {
        $path = Join-Path $Root $name
        if (-not (Test-Path $path)) {
            continue
        }
        foreach ($line in Get-Content $path) {
            $trimmed = $line.Trim()
            if (-not $trimmed -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) {
                continue
            }
            $parts = $trimmed.Split("=", 2)
            $key = $parts[0].Trim()
            $value = $parts[1].Trim().Trim('"').Trim("'")
            if ($key -and -not [Environment]::GetEnvironmentVariable($key, "Process")) {
                [Environment]::SetEnvironmentVariable($key, $value, "Process")
            }
        }
    }
}

function Resolve-PythonExe {
    param(
        [string]$Requested,
        [string]$RequestedCondaEnv
    )

    if ($Requested -and (Test-Path $Requested)) {
        return (Resolve-Path $Requested).Path
    }

    $candidates = @(
        $env:CKM_SIONNA_PYTHON,
        "$env:CONDA_PREFIX\python.exe"
    )

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path $candidate)) {
            return $candidate
        }
    }

    if ($RequestedCondaEnv) {
        $conda = Get-Command conda -ErrorAction SilentlyContinue
        if ($conda) {
            $condaCommand = $conda.Source
            if (-not $condaCommand) {
                $condaCommand = $conda.Name
            }
            $resolved = & $condaCommand run -n $RequestedCondaEnv python -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $resolved -and (Test-Path $resolved.Trim())) {
                return (Resolve-Path $resolved.Trim()).Path
            }
        }
    }

    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }

    throw "Python was not found. Set CKM_SIONNA_PYTHON, pass -PythonExe, or pass -CondaEnv."
}

Load-LocalEnv
if (-not $CondaEnv) {
    $CondaEnv = $env:CKM_SIONNA_CONDA_ENV
}
$Python = Resolve-PythonExe -Requested $PythonExe -RequestedCondaEnv $CondaEnv
$env:CKM_SIONNA_PYTHON = $Python
$EnvPrefix = Split-Path -Parent $Python
$LlvmDll = Join-Path $EnvPrefix "Library\bin\LLVM-C.dll"
$LlvmBin = Join-Path $EnvPrefix "Library\bin"

if (Test-Path $LlvmDll) {
    $env:DRJIT_LIBLLVM_PATH = $LlvmDll.Replace("\", "/")
    $env:PATH = "$LlvmBin;$env:PATH"
}

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:CKM_DEBUG = "0"
$env:CKM_PORT = [string]$Port
Remove-Item Env:CKM_FORCE_MOCK -ErrorAction SilentlyContinue

Write-Host "Using python: $Python"
if ($env:DRJIT_LIBLLVM_PATH) {
    Write-Host "Using LLVM: $env:DRJIT_LIBLLVM_PATH"
}

Set-Location $Root

do {
    & $Python app.py
    $ExitCode = $LASTEXITCODE
    if ($NoRestart) {
        exit $ExitCode
    }
    Write-Host "Server exited with code $ExitCode. Restarting in 2 seconds..."
    Start-Sleep -Seconds 2
} while ($true)
