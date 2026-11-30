# Synthesizes the 256 scripted study utterances to 16 kHz, 16-bit mono WAV (the format SimpleSTTRecorder sends),
# with the two built-in Windows voices, alternating by item: even items Microsoft Zira, odd items Microsoft David.
# Output: audio_sapi\<item>.wav and audio_sapi\index.json. Usage: powershell -File synth_sapi.ps1
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$study = Join-Path $here "data\study_utterances.txt"
$out = Join-Path $here "audio_sapi"
New-Item -ItemType Directory -Force $out | Out-Null
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$voices = @("Microsoft Zira Desktop", "Microsoft David Desktop")
$items = @()
$i = 0
foreach ($line in [System.IO.File]::ReadAllLines($study, [System.Text.Encoding]::UTF8)) {
    $t = $line.Trim()
    if ($t -eq "" -or $t.StartsWith("#")) { continue }
    $p = $t.Split("|")
    if ($p.Count -ne 3) { continue }
    $text = $p[2].Trim()
    $voice = $voices[$i % 2]
    $syn = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $syn.SelectVoice($voice)
    $wav = Join-Path $out ("{0:D3}.wav" -f $i)
    $syn.SetOutputToWaveFile($wav, $fmt)
    $syn.Speak($text)
    $syn.Dispose()
    $items += [ordered]@{ item = $i; scenario = $p[0].Trim(); cls = $p[1].Trim(); text = $text; voice = $voice; wav = ("{0:D3}.wav" -f $i) }
    $i++
}
$items | ConvertTo-Json -Depth 3 | Out-File -Encoding utf8 (Join-Path $out "index.json")
"synthesized $i utterances"
