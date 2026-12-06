# Local AI Audio/Video Transcriber für Windows

Die Anwendung transkribiert Audio- und Videodateien lokal mit `faster-whisper`. Nach Installation und Modelldownload funktioniert die Transkription offline. Bei bestehender Verbindung kann die App auf GitHub nach Programmupdates suchen. Das Ergebnis ist eine UTF-8-codierte TXT-Datei mit Zeitstempeln, aber ohne Sprechertrennung.

## Funktionsumfang

- einfache Windows-Oberfläche mit Tkinter;
- lokale Audioextraktion über FFmpeg, bevorzugt aus `imageio-ffmpeg`;
- `Systran/faster-whisper-large-v3` mit festgelegter, getesteter Modellrevision;
- automatische NVIDIA/CUDA-Erkennung mit CPU/int8-Fallback;
- stückweise Verarbeitung langer Dateien mit begrenztem temporärem Speicherbedarf;
- kontrollierter Abbruch, Bereinigung temporärer Dateien und Überschreibschutz;
- Audioformate wie MP3, WAV, M4A, AAC, FLAC, OGG, OPUS und WMA;
- Videoformate wie MP4, MKV, MOV, AVI, WEBM, M4V, MPG, MPEG, WMV und FLV.

Ob ein konkreter Codec gelesen werden kann, hängt von der verfügbaren FFmpeg-Version ab.

## Systemanforderungen

- Windows 10 oder Windows 11;
- Python **3.10 bis 3.13** von Python.org, einschließlich Tcl/Tk für Tkinter;
- ausreichend freier Speicherplatz für `.venv`, Modell und temporäre Audiostücke;
- optional eine NVIDIA-GPU mit aktuellem Treiber.

Python 3.14 und neuer wird derzeit bewusst nicht akzeptiert. Die CI prüft Python 3.10, 3.12 und 3.13 unter Windows.

## Installation

PowerShell im Projektordner öffnen:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```

Das Setup erstellt `.venv`, installiert die getesteten Abhängigkeiten, prüft Tkinter und die lokale Umgebung, lädt das ASR-Modell und führt Smoke-Checks aus.

Optional kann die NVIDIA-Laufzeit direkt mitinstalliert werden. Die zusätzlichen Pakete können deutlich über 1 GB belegen:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -InstallGpuRuntime
```

Modell-Download zunächst überspringen:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -SkipModelDownload
.\.venv\Scripts\python.exe -m transcriber_app.download_model
```

Desktop-Verknüpfung gleich beim Setup anlegen:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -CreateDesktopShortcut
```

## Reproduzierbare Versionen

Die Anwendung unterstützt laut `pyproject.toml` Python `>=3.10,<3.14`. Die direkten Laufzeitabhängigkeiten sind:

- `faster-whisper==1.2.1`
- `huggingface-hub==1.14.0`
- `imageio-ffmpeg==0.6.0`
- `cryptography==49.0.0` fuer Ed25519-Pruefung von Update-Manifests
- `packaging==26.2` fuer strikte Versions- und Kompatibilitaetspruefungen

`requirements.txt` bindet `constraints-windows.txt` ein. Darin ist auch der getestete transitive Windows-Abhängigkeitsstand festgelegt; Python 3.10 erhält für NumPy und ONNX Runtime kompatible, separat markierte Pins. Entwicklungswerkzeuge kommen aus `requirements-dev.txt`; derzeit ist dort zusätzlich `coverage[toml]==7.6.12` vorgesehen.

Verwendetes Modell:

- Repository: `Systran/faster-whisper-large-v3`
- getestete Revision: `edaa852ec7e145841d8ffdb056a99866b5f0a478`

Der Downloader lädt zuerst in ein für Repository und Revision identifiziertes Staging-Verzeichnis, prüft Artefakte, Größen und SHA256-Werte und veröffentlicht erst danach transaktional den vollständigen Stand. `model_manifest.json` hält Repository, Revision, Abschlusszeit und das geprüfte Dateiinventar fest. Eine Prozess-Sperre verhindert parallele Downloads auf dasselbe Ziel.

## Daten-, Modell- und Logpfade

Neue Benutzerdaten liegen standardmäßig außerhalb des Projektordners:

```text
%LOCALAPPDATA%\LocalAITranscriber\
├── models\faster-whisper-large-v3\
└── logs\app_start.log
```

Die Startlogdatei wird bei etwa 1 MB rotiert; bis zu drei ältere Dateien bleiben erhalten. Falls der lokale Anwendungsordner nicht beschreibbar ist, verwendet der fensterlose Launcher `%TEMP%\LocalAITranscriber\logs` als Rückfallort.

Besteht bereits der frühere Modellordner `models\faster-whisper-large-v3` im Projekt, wird er aus Kompatibilitätsgründen weiterhin verwendet. Eine bestehende Installation muss deshalb nicht erneut mehrere Gigabyte herunterladen.

Folgende Umgebungsvariablen erlauben gezielte Overrides:

- `TRANSCRIBER_DATA_DIR`: Stammordner für neue Anwendungsdaten und Logs;
- `TRANSCRIBER_MODEL_DIR`: expliziter Modellordner; hat Vorrang vor Standard- und Legacy-Pfad;
- `FFMPEG_BINARY`: expliziter Pfad zu einer FFmpeg-Programmdatei.

Beispiel für die aktuelle PowerShell-Sitzung:

```powershell
$env:TRANSCRIBER_DATA_DIR = "D:\LocalAITranscriber"
$env:TRANSCRIBER_MODEL_DIR = "D:\Modelle\faster-whisper-large-v3"
.\.venv\Scripts\python.exe -m transcriber_app
```

Transkripte werden weiterhin in dem in der Oberfläche gewählten Ausgabeordner gespeichert.

## Start

Ohne sichtbares Konsolenfenster:

- `Start_Transcriber.vbs` doppelt anklicken.

Mit sichtbarer Konsole für die Fehlersuche:

- `Start_Transcriber.bat` doppelt anklicken.

Aus PowerShell:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app
```

Eine Desktop-Verknüpfung lässt sich auch später erstellen:

```powershell
powershell -ExecutionPolicy Bypass -File .\create_desktop_shortcut.ps1
```

## Nutzung und Qualitätsprofile

1. `Datei auswaehlen` anklicken und eine Audio- oder Videodatei wählen.
2. Ausgabeordner prüfen oder ändern.
3. Qualitätsprofil und Sprache wählen.
4. `Transkript erstellen` anklicken.

Die sichtbaren Profilnamen sind auf stabile interne IDs abgebildet. Dadurch hängen gespeicherte Optionen und Pipeline-Aufrufe nicht von übersetzten Oberflächentexten ab; die bisherigen deutschen Bezeichnungen werden aus Kompatibilitätsgründen weiterhin verstanden.

- `Beste Qualitaet` (`best_quality`): large-v3, Beam Search 5, `best_of=5`, mehrere Temperaturen und Kontext zwischen Segmenten; langsamer und qualitätsorientiert.
- `Schneller Modus` (`fast`): dasselbe lokale Modell, Beam Search 1, `best_of=1`, Temperatur 0 und kein fortlaufender Textkontext; weniger Suchaufwand.

Beide Profile verwenden einen Sprachaktivitätsfilter und arbeiten vollständig lokal.

## Ausgabeformat

```text
[00:00:03 - 00:00:12] Beispieltext aus der Aufnahme.
[00:00:13 - 00:00:20] Weiterer transkribierter Abschnitt.
```

Die Datei wird als UTF-8 gespeichert. Vorhandene Transkripte werden nicht überschrieben; die Anwendung reserviert atomar einen freien Namen und ergänzt bei Bedarf Zeitstempel und Zähler.

## Lange Dateien und Abbruch

FFmpeg erzeugt standardmäßig jeweils höchstens 30 Minuten lange WAV-Stücke. Die Pipeline transkribiert ein Stück, schreibt das Ergebnis und löscht das Stück, bevor sie das nächste anfordert. Damit wird nicht zuerst die gesamte Aufnahme als WAV auf der Festplatte materialisiert. FFmpeg-Ausgaben werden ebenfalls nicht unbegrenzt im Arbeitsspeicher gesammelt.

Wenn die Tonspur im Video später beginnt oder Lücken enthält, bleiben diese Zeitabstände beim Dekodieren erhalten. Die Zeitstempel im Transkript beziehen sich auf die Medienzeit. Den genauen Beginn und das Ende jeder Sprachpassage schätzt das Modell.

Während einer Transkription steht `Abbrechen` zur Verfügung. Bei laufendem FFmpeg wird der Prozess kontrolliert beendet; während nativer Modellinitialisierung oder eines blockierenden Inferenzschritts greift der Abbruch, sobald die Bibliothek wieder an Python zurückgibt. Beim Schließen des Fensters fragt die Anwendung nach und bleibt mit einem Wartehinweis sichtbar, bis Rollback und Cleanup sicher abgeschlossen sind.

Reservierte Ausgabedateien, `.partial`-Dateien, Audiostücke und private Arbeitsordner werden bei Erfolg, Fehler und Abbruch bereinigt. Ein fertiges Transkript wird erst durch einen abschließenden atomaren Commit sichtbar.

## GPU und CPU

Die Anwendung prüft NVIDIA über `nvidia-smi`, CTranslate2 und zusammengehörige CUDA-DLL-Sätze. Nur wenn alle Voraussetzungen erfüllt und die gefundenen DLLs über kanonische Pfade ladbar sind, wird `cuda/float16` versucht. Andernfalls wird `cpu/int8` verwendet.

Schlägt das Laden oder die Inferenz mit einem eindeutig CUDA-/CTranslate2-bezogenen Fehler fehl, wird das Modell freigegeben und der betroffene Chunk auf CPU erneut versucht. Ein bewusst angeforderter CPU-Lauf überspringt die GPU-Erkennung.

Optionale NVIDIA-Pakete nachinstallieren und anschließend strikt prüfen:

```powershell
powershell -ExecutionPolicy Bypass -File .\install_gpu_runtime_windows.ps1
```

Typische Ursachen für CPU-Fallback sind ein alter Treiber, fehlende oder unpassende CUDA/cuDNN-DLLs und zu wenig VRAM. Die Oberfläche und das Log zeigen den tatsächlich verwendeten Modus.

## Diagnose und Smoke-Checks

Der Umgebungsbericht klassifiziert jede Prüfung als:

- `PASS`: Voraussetzung erfüllt;
- `WARN`: optionale Funktion fehlt oder ist eingeschränkt, die Grundfunktion kann weiter nutzbar sein;
- `FAIL`: notwendige Voraussetzung fehlt.

Standarddiagnose:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app.env_report
```

Eine fehlende GPU ist dabei nur eine Warnung. Für einen Rechner, der zwingend per GPU transkribieren soll, macht `--require-gpu` fehlende NVIDIA-, CUDA-DLL- oder CTranslate2-CUDA-Unterstützung zu einem Fehler und liefert einen Exitcode ungleich null:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app.env_report --require-gpu
```

Smoke-Checks prüfen unter anderem Tkinter, Projektdateien, UTF-8-Ausgabe, Überschreibschutz, Modell, FFmpeg und GPU-Fallback-Klassifizierung:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app.smoke_checks
```

Der normale Smoke-Check behandelt ein fehlendes oder unvollständiges Modell als `FAIL`. Für ein bewusst ohne Modell ausgeführtes Setup kann es vorübergehend als `WARN` zugelassen werden:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app.smoke_checks --allow-missing-model
```

Zusätzlicher lokaler FFmpeg-Medientest:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app.smoke_checks --with-media
```

Smoke-Checks und Umgebungsbericht liefern Exitcode 1, sobald mindestens ein `FAIL` vorliegt.

## Tests und Coverage

Entwicklungsabhängigkeiten installieren:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Unit-Tests ausführlich ausführen:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Branch-Coverage messen und den in `pyproject.toml` festgelegten Mindestwert von 80 % für die Transkriptions-Kernmodule erzwingen:

```powershell
.\.venv\Scripts\python.exe -m coverage run --branch -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m coverage report
```

GUI-Ansicht, Installer/Downloader, manuelle Smoke-Checks und Entry-Points besitzen eigene kopflose beziehungsweise szenariobasierte Tests, zählen aber nicht in das Kernmodul-Gate. Dadurch misst die 80-%-Grenze die eigentliche Transkriptions-, Modell-, GPU- und FFmpeg-Logik und wird nicht durch rein darstellenden Tkinter-Code verzerrt.

Die GitHub-Actions-Konfiguration `.github/workflows/tests.yml` führt diese Prüfungen bei Pushes und Pull Requests unter Windows mit Python 3.10, 3.12 und 3.13 aus. Zusätzlich wird die GUI ohne Fenster importiert:

```powershell
.\.venv\Scripts\python.exe -m transcriber_app --self-test
```

## Signierte Updates

Version 0.3.0 enthaelt eine integrierte, nicht blockierende Updatepruefung. Die
Schaltflaeche `Nach Updates suchen` fragt ausschliesslich das fest in der App
eingebettete oeffentliche GitHub-Repository ab. Sobald diese Releasequelle
aktiviert ist, wird ausserdem kurz nach dem Start automatisch nach einer neuen
stabilen Version gesucht. Ein Netz- oder GitHub-Ausfall beeintraechtigt die
Transkription nicht.

Ein Update wird nur angeboten, wenn alle folgenden Pruefungen erfolgreich sind:

- Das GitHub Release ist weder Entwurf noch Vorabversion.
- Release-Tag und Manifestversion stimmen ueberein.
- Das Manifest ist nicht abgelaufen und wurde mit einem eingebetteten
  Ed25519-Public-Key signiert.
- Versionsnummer und Release-Sequenz verhindern Downgrades.
- Python-Version, Modell-Commit und Anwendungspaket sind kompatibel.
- Name, Groesse und SHA-256 des expliziten ZIP-Artefakts stimmen.
- Das ZIP enthaelt keine Traversalpfade, symbolischen Links, Windows-
  Geraetenamen, Kollisionen oder auffaellige Kompressionsverhaeltnisse.

Nach ausdruecklicher Zustimmung wird die neue Version in einem eigenen
Versionsordner samt eigener virtueller Python-Umgebung aufgebaut. Erst nach
erfolgreichem Import-, Modell- und Smoke-Test am finalen Versionspfad schliesst
sich die App. Ein kleiner Helfer aktiviert die vorbereitete Version atomar und
startet sie direkt. Erst wenn der neue GUI-Prozess einen Health-Marker meldet,
wird die hoehere Release-Sequenz festgeschrieben und der Erfolgsdialog gezeigt.
Bei Startfehler oder Timeout werden Versionszeiger und Sequenz automatisch
zurueckgesetzt und die vorige Version neu gestartet. Die vorige Version bleibt
ausserdem erhalten und kann notfalls durch Zuruecksetzen von
`%LOCALAPPDATA%\LocalAITranscriber\current-version.txt` reaktiviert werden.

Der Aktivierungshelfer beendet vor dem automatischen Rückstart einen bereits
gestarteten Kandidaten. Kann Windows dessen Beendigung nicht bestätigen, hält
der Helfer den Fehler fest. Schließe in diesem Fall die neue Anwendung und
starte den Transcriber erneut über die Basisinstallation.

Die Windows-Startskripte im Basisordner werden bei einem In-App-Update nicht
ersetzt. Bei einer älteren Basisinstallation kann der Diagnose-Start über
`Start_Transcriber.bat` deshalb weiterhin die Basisversion öffnen. Für diese
Installation verwendet `Start_Transcriber.vbs` den aktiven Versionszeiger.

War die optionale NVIDIA-Laufzeit in der aktiven Umgebung vollstaendig
installiert, baut die Updatevorbereitung auch die im neuen Release getesteten
GPU-Pakete in die Kandidatenumgebung ein. Andernfalls bleibt der CPU-Fallback
unveraendert erhalten.

### Konfigurierte Releasequelle und Schlüsselrotation

Das Repository verwendet keinen Demo-Vertrauensanker. Fuer diese lokale
Einzelplatzinstallation wurde das reale Ed25519-Paar im Projektstamm erzeugt:

- privater Schluessel: `local-ai-transcriber.release-private-key.pem`
  (durch `.gitignore` ausgeschlossen);
- oeffentlicher Schluessel: `local-ai-transcriber.release-public-key.pem`;
- eingebettete Key-ID: `local-2026-01`.

Als Releasequelle ist `EndBaal/local-ai-transcriber` bereits zusammen mit dem
öffentlichen Schlüssel in `transcriber_app/release_config.py` hinterlegt.
Wer die Vertrauenskonfiguration für einen eigenen Build bewusst neu setzt,
kann sie mit dem mitgelieferten Werkzeug erzeugen:

```powershell
.\.venv\Scripts\python.exe .\scripts\configure_update_trust.py `
  --repository EndBaal/local-ai-transcriber `
  --key-id local-2026-01 `
  --public-key .\local-ai-transcriber.release-public-key.pem
```

Ein Nachfolgeschluessel kann fuer eine Rotation bereits vorab mit
`--additional-key neue-key-id=C:\sicher\next-public-key.pem` eingebettet werden.

Der private Schluessel liegt auf ausdruecklichen Wunsch lokal im Projektordner,
darf aber niemals nach Git oder GitHub uebernommen werden. Das Release-Werkzeug
nimmt ihn nicht in das Anwendungsarchiv auf. Fuer eine Rotation kann
`TRUSTED_UPDATE_KEYS` vorab um einen Nachfolgeschluessel erweitert werden.

### Release-Artefakte bauen und signieren

Die Versionsnummern in `pyproject.toml` und `transcriber_app/__init__.py` sowie
die getesteten Komponentenpins werden zuerst aktualisiert und vollstaendig
getestet. Anschliessend erstellt das Offline-Werkzeug das Anwendungs-ZIP, das
signierte Manifest und die getrennte Signatur:

```powershell
.\.venv\Scripts\python.exe .\scripts\build_update_release.py `
  --private-key .\local-ai-transcriber.release-private-key.pem `
  --key-id local-2026-01 `
  --sequence 1 `
  --release-notes .\release-notes.md
```

Die drei Dateien aus `release-assets` werden als explizite Assets desselben
GitHub Releases mit dem Tag `v<Version>` hochgeladen:

- `local-ai-transcriber-<Version>.zip`
- `update-manifest.json`
- `update-manifest.json.sig`

Für das vorhandene Manifestformat ist 0.3.0 die älteste kompatible
Updater-Version. Der Builder trägt sie standardmäßig ein. Erfordert ein
Folgerelease einen neueren Updater, legt `--min-updater-version` die höhere
Mindestversion fest.

Danach wird das GitHub Release unveraenderlich geschaltet. Dateien eines bereits
veroeffentlichten Releases werden nie ersetzt; Korrekturen erhalten eine neue
Patchversion und eine hoehere Release-Sequenz. Automatisch von GitHub erzeugte
Quellcodearchive werden vom Updater nicht verwendet.

### Update- und Datenpfade

```text
%LOCALAPPDATA%\LocalAITranscriber\
|-- current-version.txt
|-- update-state.json
|-- versions\<Version>\
`-- updates\
```

Die Modellfreigabe bleibt an einen vollstaendigen Hugging-Face-Commit gebunden.
Ein neues Modell wird in einem revisionsbezogenen Verzeichnis abgelegt, damit
die vorherige Anwendungsversion weiterhin auf ihren getesteten Modellstand
zurueckfallen kann.

## Datenschutz und Grenzen

Audio und Transkript werden lokal verarbeitet. Bei der Einrichtung lädt das Setup Pakete und das Modell herunter. Die App fragt kurz nach dem Start und beim Klick auf „Nach Updates suchen“ Release-Metadaten bei GitHub ab und prüft das signierte Manifest. Dafür übermittelt sie keine Aufnahmen oder Transkripte. Erst nach Bestätigung lädt sie das Programmpaket und bei Bedarf weitere Abhängigkeiten oder Modelldaten. Bei fehlender Verbindung bleibt die lokale Transkription nutzbar.

Akzente, Musik, Hintergrundgeräusche, leise oder gleichzeitige Stimmen, Fachbegriffe und beschädigte Medien können die Erkennungsqualität von Whisper large-v3 verschlechtern.

Sprechertrennung ist bewusst nicht aktiviert. Eine robuste lokale Offline-Lösung ohne API-Key oder zugriffsbeschränktes Zusatzmodell ist für diese Windows-Anwendung derzeit nicht zuverlässig genug.

## Architektur und wichtige Dateien

- `transcriber_app/config.py`: Datenpfade, Modellrevision, Sprachen und stabile Qualitätsprofile.
- `transcriber_app/gui.py`: Tkinter-Oberfläche, typisierte UI-Ereignisse, Worker-Lifecycle und Abbruchsteuerung.
- `transcriber_app/pipeline.py`: Orchestrierung, Optionsvalidierung, GPU-zu-CPU-Retry und atomare Transkript-Transaktion.
- `transcriber_app/ffmpeg_tools.py`: gestreamte Chunk-Erzeugung, begrenzte FFmpeg-Diagnosen und Prozessabbruch.
- `transcriber_app/model_manager.py`: Modellvollständigkeit, Offline-Laden und Geräteauswahl.
- `transcriber_app/gpu.py`: gecachte, threadsichere GPU-/CUDA-Erkennung und DLL-Aktivierung.
- `transcriber_app/download_model.py`: revisionsgebundener Download, Validierung und atomare Veröffentlichung.
- `transcriber_app/env_report.py`: lokale Laufzeitdiagnose mit optional strikter GPU-Anforderung.
- `transcriber_app/smoke_checks.py`: funktionale Installations- und Medienchecks.
- `transcriber_app/win_launcher.py`: fensterloser Start, Fehlerdialog, Log-Fallback und Rotation.
- `pyproject.toml`, `constraints-windows.txt`: Paketmetadaten, getestete Versionen und Coverage-Grenze.
- `.github/workflows/tests.yml`: Windows-Testmatrix und CI-Prüfungen.
