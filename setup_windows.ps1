param(
    [string]$ModelId = "Systran/faster-whisper-large-v3",
    [string]$ModelRevision = "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    [switch]$SkipModelDownload,
    [switch]$InstallGpuRuntime,
    [switch]$CreateDesktopShortcut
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

function Test-PythonCandidate {
    param(
        [string]$Exe,
        [string[]]$Args
    )
    $command = Get-Command $Exe -ErrorAction SilentlyContinue
    if (-not $command) {
        return $null
    }

    $probe = "import sys; raise SystemExit(0 if (3,10) <= sys.version_info < (3,14) else 1)"
    try {
        & $Exe @Args -c $probe 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            return @{
                Exe = $Exe
                Args = $Args
            }
        }
    }
    catch {
        return $null
    }
    return $null
}

function Find-Python {
    $candidates = @(
        @{ Exe = "py"; Args = @("-3.13") },
        @{ Exe = "py"; Args = @("-3.12") },
        @{ Exe = "py"; Args = @("-3.11") },
        @{ Exe = "py"; Args = @("-3.10") },
        @{ Exe = "python"; Args = @() },
        @{ Exe = "python3"; Args = @() }
    )

    foreach ($candidate in $candidates) {
        $found = Test-PythonCandidate -Exe $candidate.Exe -Args $candidate.Args
        if ($found) {
            return $found
        }
    }
    return $null
}

$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$InstallRoot = if ($env:TRANSCRIBER_INSTALL_ROOT) { $env:TRANSCRIBER_INSTALL_ROOT } else { $ScriptRoot }
$DataRoot = if ($env:TRANSCRIBER_DATA_DIR) { $env:TRANSCRIBER_DATA_DIR } else { Join-Path $env:LOCALAPPDATA "LocalAITranscriber" }
$ProjectRoot = $ScriptRoot
$CurrentVersionFile = Join-Path $DataRoot "current-version.txt"
if (Test-Path -LiteralPath $CurrentVersionFile) {
    $CurrentVersion = (Get-Content -LiteralPath $CurrentVersionFile -TotalCount 1).Trim()
    $ActiveRoot = Join-Path (Join-Path $DataRoot "versions") $CurrentVersion
    if (Test-Path -LiteralPath (Join-Path $ActiveRoot "requirements.txt")) {
        $ProjectRoot = $ActiveRoot
    }
}
Set-Location $ProjectRoot

Write-Step "Python pruefen"
$Python = Find-Python
if (-not $Python) {
    Write-Host "Eine unterstuetzte Python-Version (3.10 bis 3.13) wurde nicht gefunden." -ForegroundColor Red
    Write-Host "Bitte installieren Sie Python fuer Windows von https://www.python.org/downloads/windows/"
    Write-Host "Wichtig: Beim Installieren 'Add python.exe to PATH' aktivieren."
    Write-Host "Danach dieses Setup erneut starten:"
    Write-Host "  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1"
    exit 10
}
$PythonExe = [string]$Python["Exe"]
$PythonArgs = [string[]]$Python["Args"]
Write-Host "Python gefunden: $PythonExe $($PythonArgs -join ' ')"

Write-Step "Virtuelle Umgebung vorbereiten"
if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    Invoke-Checked -File $PythonExe -Arguments ($PythonArgs + @("-m", "venv", ".venv")) -ErrorMessage "Virtuelle Umgebung konnte nicht erstellt werden."
}
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Die virtuelle Umgebung konnte nicht erstellt werden." -ForegroundColor Red
    exit 11
}

Write-Step "Python-Pakete installieren"
Invoke-Checked -File $VenvPython -Arguments @("-m", "pip", "install", "--upgrade", "--constraint", "constraints-windows.txt", "pip", "setuptools", "wheel") -ErrorMessage "pip konnte nicht auf den getesteten Stand gebracht werden."
Invoke-Checked -File $VenvPython -Arguments @("-m", "pip", "install", "-r", "requirements.txt") -ErrorMessage "Projektabhaengigkeiten konnten nicht installiert werden."

Write-Step "Tkinter-GUI pruefen"
& $VenvPython -c "import tkinter; root = tkinter.Tk(); root.destroy(); print('Tkinter OK')"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Tkinter konnte kein Windows-Fenster oeffnen." -ForegroundColor Red
    Write-Host "Bitte verwenden Sie die normale Python.org-Installation fuer Windows inklusive Tcl/Tk."
    exit 12
}

Write-Step "Lokale Umgebung pruefen"
Invoke-Checked -File $VenvPython -Arguments @("-m", "transcriber_app.env_report") -ErrorMessage "Die lokale Umgebung ist nicht einsatzbereit."

if (-not $SkipModelDownload) {
    Write-Step "Lokales Speech-to-Text-Modell herunterladen"
    $ModelArguments = @("-m", "transcriber_app.download_model")
    if ($PSBoundParameters.ContainsKey("ModelId")) { $ModelArguments += @("--model-id", $ModelId) }
    if ($PSBoundParameters.ContainsKey("ModelRevision")) { $ModelArguments += @("--revision", $ModelRevision) }
    Invoke-Checked -File $VenvPython -Arguments $ModelArguments -ErrorMessage "Modell-Download ist fehlgeschlagen."
}
else {
    Write-Host "Modelldownload wurde uebersprungen. Die App transkribiert erst nach lokal vorhandenem Modell."
}

if ($InstallGpuRuntime) {
    Write-Step "Optionale NVIDIA GPU-Runtime installieren"
    Invoke-Checked -File "powershell" -Arguments @("-ExecutionPolicy", "Bypass", "-File", (Join-Path $InstallRoot "install_gpu_runtime_windows.ps1")) -ErrorMessage "Optionale GPU-Runtime-Installation ist fehlgeschlagen."
}

Write-Step "Smoke-Checks"
$SmokeArgs = @("-m", "transcriber_app.smoke_checks")
if ($SkipModelDownload) {
    $SmokeArgs += "--allow-missing-model"
}
Invoke-Checked -File $VenvPython -Arguments $SmokeArgs -ErrorMessage "Smoke-Checks sind fehlgeschlagen."

if ($CreateDesktopShortcut) {
    Write-Step "Desktop-Verknuepfung erstellen"
    Invoke-Checked -File "powershell" -Arguments @("-ExecutionPolicy", "Bypass", "-File", (Join-Path $InstallRoot "create_desktop_shortcut.ps1")) -ErrorMessage "Desktop-Verknuepfung konnte nicht erstellt werden."
}

Write-Step "Fertig"
Write-Host "Start per Doppelklick ohne Konsolenfenster: Start_Transcriber.vbs"
Write-Host "Diagnose-Start mit sichtbarer Konsole: Start_Transcriber.bat"
Write-Host "Optional Desktop-Link: powershell -ExecutionPolicy Bypass -File .\create_desktop_shortcut.ps1"
