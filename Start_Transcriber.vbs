Option Explicit

Dim shell, fso, scriptDir, pythonw, command, dataDir, currentFile, version, versionDir, stream

Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
Set shell = CreateObject("WScript.Shell")
shell.Environment("PROCESS")("TRANSCRIBER_INSTALL_ROOT") = scriptDir

dataDir = shell.ExpandEnvironmentStrings("%TRANSCRIBER_DATA_DIR%")
If dataDir = "%TRANSCRIBER_DATA_DIR%" Or dataDir = "" Then
    dataDir = fso.BuildPath(shell.ExpandEnvironmentStrings("%LOCALAPPDATA%"), "LocalAITranscriber")
End If
currentFile = fso.BuildPath(dataDir, "current-version.txt")
versionDir = scriptDir
If fso.FileExists(currentFile) Then
    Set stream = fso.OpenTextFile(currentFile, 1, False)
    version = Trim(stream.ReadLine)
    stream.Close
    If version <> "" Then versionDir = fso.BuildPath(fso.BuildPath(dataDir, "versions"), version)
End If
pythonw = fso.BuildPath(versionDir, ".venv\Scripts\pythonw.exe")
If Not fso.FileExists(pythonw) And versionDir <> scriptDir Then
    versionDir = scriptDir
    pythonw = fso.BuildPath(versionDir, ".venv\Scripts\pythonw.exe")
End If

If Not fso.FileExists(pythonw) Then
    MsgBox "Die lokale Python-Umgebung fehlt." & vbCrLf & vbCrLf & _
        "Bitte fuehren Sie zuerst setup_windows.ps1 aus:" & vbCrLf & _
        "powershell -ExecutionPolicy Bypass -File """ & fso.BuildPath(scriptDir, "setup_windows.ps1") & """", _
        vbCritical, "Local AI Transcriber"
    WScript.Quit 1
End If

shell.CurrentDirectory = versionDir
command = """" & pythonw & """ -m transcriber_app.win_launcher"
On Error Resume Next
shell.Run command, 0, False
If Err.Number <> 0 Then
    MsgBox "Die App konnte nicht gestartet werden." & vbCrLf & vbCrLf & _
        "Bitte starten Sie Start_Transcriber.bat fuer weitere Hinweise." & vbCrLf & _
        "Fehler: " & Err.Description, vbCritical, "Local AI Transcriber"
    WScript.Quit 2
End If
On Error GoTo 0
