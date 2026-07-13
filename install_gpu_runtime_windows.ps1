param(
    [switch]$ForceReinstall
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "== $Message" -ForegroundColor Cyan
}

function Invoke-Checked {
    param(
        [string]$File,
        [string[]]$Arguments,
        [string]$ErrorMessage
    )
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        Write-Host $ErrorMessage -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$InstallRoot = if ($env:TRANSCRIBER_INSTALL_ROOT) { $env:TRANSCRIBER_INSTALL_ROOT } else { $ScriptRoot }
$DataRoot = if ($env:TRANSCRIBER_DATA_DIR) { $env:TRANSCRIBER_DATA_DIR } else { Join-Path $env:LOCALAPPDATA "LocalAITranscriber" }
$ProjectRoot = $ScriptRoot
$CurrentVersionFile = Join-Path $DataRoot "current-version.txt"
if (Test-Path -LiteralPath $CurrentVersionFile) {
    $CurrentVersion = (Get-Content -LiteralPath $CurrentVersionFile -TotalCount 1).Trim()
    $ActiveRoot = Join-Path (Join-Path $DataRoot "versions") $CurrentVersion
    if (Test-Path -LiteralPath (Join-Path $ActiveRoot ".venv\Scripts\python.exe")) {
        $ProjectRoot = $ActiveRoot
    }
}
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Die lokale Python-Umgebung fehlt." -ForegroundColor Red
    Write-Host "Bitte zuerst das normale Setup ausfuehren:"
    Write-Host "  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1"
    exit 10
}

Write-Step "NVIDIA GPU-Runtime fuer faster-whisper installieren"
Write-Host "Dieses optionale Setup installiert grosse NVIDIA-Python-Pakete in .venv:"
Write-Host "  - nvidia-cublas-cu12"
Write-Host "  - nvidia-cudnn-cu12 9.x"
Write-Host "Die Pakete koennen zusammen deutlich ueber 1 GB belegen."
Write-Host "Die Transkription bleibt lokal; es werden keine Audioinhalte hochgeladen."

$Packages = @(
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12>=9,<10"
)

$PipArgs = @("-m", "pip", "install", "--upgrade", "--constraint", "constraints-windows.txt")
if ($ForceReinstall) {
    $PipArgs += "--force-reinstall"
}
$PipArgs += $Packages

Invoke-Checked -File $VenvPython -Arguments $PipArgs -ErrorMessage "GPU-Runtime-Pakete konnten nicht installiert werden."

Write-Step "GPU-Runtime pruefen"
Invoke-Checked -File $VenvPython -Arguments @("-m", "transcriber_app.env_report", "--require-gpu") -ErrorMessage "Die GPU-Runtime wurde installiert, ist aber noch nicht einsatzbereit."

Write-Host ""
Write-Host "Fertig. Bitte die App komplett neu starten:"
Write-Host "  .\Start_Transcriber.bat"
