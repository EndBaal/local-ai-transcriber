$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Launcher = Join-Path $ProjectRoot "Start_Transcriber.vbs"
$WScript = Join-Path $env:SystemRoot "System32\wscript.exe"
$Icon = Join-Path $ProjectRoot "assets\local_ai_transcriber_matrix.ico"

if (-not (Test-Path $Launcher)) {
    Write-Host "Start_Transcriber.vbs wurde nicht gefunden: $Launcher" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $WScript)) {
    Write-Host "wscript.exe wurde nicht gefunden: $WScript" -ForegroundColor Red
    exit 1
}

$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "Local AI Transcriber.lnk"

$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $WScript
$Shortcut.Arguments = "`"$Launcher`""
$Shortcut.WorkingDirectory = $ProjectRoot
if (Test-Path $Icon) {
    $Shortcut.IconLocation = $Icon
}
else {
    $Shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,167"
}
$Shortcut.Description = "Local AI Transcriber ohne Konsolenfenster starten"
$Shortcut.Save()

if (-not (Test-Path -LiteralPath $ShortcutPath -PathType Leaf)) {
    Write-Host "Die Desktop-Verknuepfung wurde nicht gespeichert: $ShortcutPath" -ForegroundColor Red
    exit 2
}

Write-Host "Desktop-Verknuepfung erstellt:"
Write-Host $ShortcutPath
Write-Host "Ziel:"
Write-Host "$WScript `"$Launcher`""
