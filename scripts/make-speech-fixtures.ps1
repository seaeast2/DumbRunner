param(
    [string]$OutputDir = 'build/speech-fixtures',
    [string]$Voice = 'Microsoft Heami Desktop'
)
# Run with PowerShell 7 on Windows. No audio is sent to a playback device.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
[System.IO.Directory]::CreateDirectory($dir) | Out-Null
$sentences = @(
    '안녕하세요. 오늘은 날씨가 정말 좋습니다.'
    '오늘 오후에 비가 올 예정입니다.'
    '내일 아침에 다시 만나요.'
    '기차가 곧 출발합니다.'
    '이번 회의는 금요일에 열립니다.'
    '서울에서 부산까지 얼마나 걸리나요?'
    '김민수 씨가 도착했습니다.'
    '이서연 선생님을 찾고 있습니다.'
    '회의 시간은 오후 세 시입니다.'
    '책 두 권과 연필 다섯 자루가 필요합니다.'
    '파란색 가방을 의자 위에 올려 주세요.'
    '빨간 불이 켜지면 멈추세요.'
    '여기에서 왼쪽으로 돌아가세요.'
    '창문을 열어 주시겠어요?'
    '저녁에는 가족과 함께 산책합니다.'
    '다음 주에 제주도로 여행을 갑니다.'
    '휴대 전화를 책상 위에 놓았습니다.'
    '맛있는 점심을 준비했습니다.'
    '지금입니다.'
    '문을 닫고 조용히 기다려 주세요.'
)
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $synth.SelectVoice($Voice)
    $audio = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $cases = for ($i = 0; $i -lt $sentences.Count; ++$i) {
        $file = 'ko-{0:D2}.wav' -f ($i+1)
        $synth.SetOutputToWaveFile((Join-Path $dir $file), $audio)
        $synth.Speak($sentences[$i])
        $synth.SetOutputToNull()
        [ordered]@{ file=$file; text=$sentences[$i] }
    }
    $manifest = [ordered]@{ voice=$Voice; cases=$cases }
    # Separate command fixture, excluded from the fixed 20-utterance CER set.
    $synth.SetOutputToWaveFile((Join-Path $dir 'voice-translate.wav'), $audio)
    $synth.Speak('이 문장을 영어로 번역해 줘. 내일 다시 만나요.')
    $synth.SetOutputToNull()
    $manifest | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $dir 'manifest.json') -Encoding utf8
    Write-Output "Created $($cases.Count) Korean speech samples in $dir"
} finally {
    $synth.Dispose()
}
