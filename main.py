import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt




def run_audio_forensic_experiment(audio_path):
    # 1. 오디오 로드 (Mixed Waveform)
    y, sr = librosa.load(audio_path, sr=16000)

    # 2. VAD 적용 (음성 활동 구간 검출)
    # top_db를 조절하여 민감도를 설정할 수 있습니다.
    intervals = librosa.effects.split(y, top_db=30)

    # 3. STFT 변환 (Mixed Spectrogram)
    D = librosa.stft(y)
    S_mixed, phase = librosa.magphase(D)

    # 4. [실험적 분리] Median Filtering을 이용한 Harmonic-Percussive 분리
    # 포렌식 기초 실험에서 음성(Harmonic)과 배경잡음(Percussive)을 나누는 흔한 방식입니다.
    S_speech, S_env = librosa.decompose.hpss(S_mixed)

    # 5. 시간 영역으로 복원 (iSTFT)
    y_speech = librosa.istft(S_speech * phase)
    y_env = librosa.istft(S_env * phase)

    # 6. 결과 시각화
    plt.figure(figsize=(12, 10))

    # 원본 파형 및 VAD 구간
    plt.subplot(3, 1, 1)
    librosa.display.waveshow(y, sr=sr, alpha=0.5, label='Mixed')
    for start, end in intervals:
        plt.axvspan(start / sr, end / sr, color='red', alpha=0.2, label='VAD (Speech)')
    plt.title("Mixed Waveform & VAD Intervals")
    plt.legend()

    # 분리된 음성 스펙트로그램
    plt.subplot(3, 1, 2)
    librosa.display.specshow(librosa.amplitude_to_db(S_speech, ref=np.max), sr=sr, y_axis='log')
    plt.title("Separated Speech Spectrogram (Harmonic)")
    plt.colorbar(format='%+2.0f dB')

    # 분리된 환경음 스펙트로그램
    plt.subplot(3, 1, 3)
    librosa.display.specshow(librosa.amplitude_to_db(S_env, ref=np.max), sr=sr, y_axis='log', x_axis='time')
    plt.title("Separated Environment Spectrogram (Percussive/Noise)")
    plt.colorbar(format='%+2.0f dB')

    plt.tight_layout()
    plt.show()

    return y_speech, y_env, sr






speech, env, sr = run_audio_forensic_experiment('0jiu0RNizU8_000160.wav')
