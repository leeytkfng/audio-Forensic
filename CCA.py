import librosa
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import CCA
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr


def extract_lfcc(y, sr, n_lfcc=20):
    # STFT
    S = np.abs(librosa.stft(y))
    # 선형 필터뱅크 (LFCC용)
    linear_filter = librosa.filters.mel(
        sr=sr, n_fft=2048, n_mels=128,
        fmin=0, fmax=sr // 2,
        norm=None
    )
    # 선형 스펙트럼
    linear_spec = np.dot(linear_filter, S)
    linear_spec = np.log(linear_spec + 1e-8)
    # DCT로 LFCC 추출
    lfcc = librosa.feature.mfcc(
        S=linear_spec, n_mfcc=n_lfcc
    )
    return lfcc  # (n_lfcc, time)


def compute_kl_divergence(lfcc1, lfcc2):
    # 각 LFCC의 평균/분산으로 가우시안 근사
    mu1, std1 = lfcc1.mean(axis=1), lfcc1.std(axis=1)
    mu2, std2 = lfcc2.mean(axis=1), lfcc2.std(axis=1)

    # KL divergence (가우시안 간)
    kl = np.log(std2 / std1) + \
         (std1 ** 2 + (mu1 - mu2) ** 2) / (2 * std2 ** 2) - 0.5
    return kl.mean()


def compute_phase_coherence(y1, y2):
    D1 = librosa.stft(y1)
    D2 = librosa.stft(y2)

    phase1 = np.angle(D1)
    phase2 = np.angle(D2)

    # 위상 차이의 코사인 평균
    coherence = np.mean(np.cos(phase1 - phase2))
    return coherence


def run_experiment(audio_path, label="unknown"):
    y, sr = librosa.load(audio_path, sr=16000)

    # HPSS 분리
    D = librosa.stft(y)
    S_mixed, phase = librosa.magphase(D)
    S_speech, S_env = librosa.decompose.hpss(S_mixed)

    y_speech = librosa.istft(S_speech * phase)
    y_env = librosa.istft(S_env * phase)

    # LFCC 추출
    lfcc_speech = extract_lfcc(y_speech, sr)
    lfcc_env = extract_lfcc(y_env, sr)

    # KL Divergence
    kl_div = compute_kl_divergence(lfcc_speech, lfcc_env)

    # Phase Coherence
    phase_coh = compute_phase_coherence(y_speech, y_env)

    # CCA 상관계수
    min_len = min(lfcc_speech.shape[1], lfcc_env.shape[1])
    X = lfcc_speech[:, :min_len].T  # (time, n_lfcc)
    Y = lfcc_env[:, :min_len].T

    cca = CCA(n_components=5)
    X_c, Y_c = cca.fit_transform(X, Y)
    r = pearsonr(X_c[:, 0], Y_c[:, 0])[0]

    print(f"\n{'=' * 40}")
    print(f"파일: {audio_path} [{label}]")
    print(f"LFCC KL-Divergence: {kl_div:.4f}")
    print(f"Phase Coherence:    {phase_coh:.4f}")
    print(f"CCA 상관계수 (r):   {r:.4f}")
    print(f"{'=' * 40}")

    return {
        'kl_div': kl_div,
        'phase_coherence': phase_coh,
        'cca_r': r
    }

# 진짜 오디오 (Class 0)
real_result = run_experiment('bonafide_0_119.mp3', label='REAL')

# Scene Fake (Class 2)
fake_result = run_experiment('spoof_bonafide_0001.wav', label='FAKE')

# 비교
print("\n결과 비교:")
print(f"KL-div  Real: {real_result['kl_div']:.4f} | Fake: {fake_result['kl_div']:.4f}")
print(f"Phase   Real: {real_result['phase_coherence']:.4f} | Fake: {fake_result['phase_coherence']:.4f}")
print(f"CCA r   Real: {real_result['cca_r']:.4f} | Fake: {fake_result['cca_r']:.4f}")

# ##
# **기대하는 결과:**
# ```
# 진짜 오디오:
#   KL-div: 낮음 (분포 비슷)
#   Phase: 높음 (위상 일치)
#   CCA r: 높음 (상관 높음)
#
# Scene Fake:
#   KL-div: 높음 (분포 다름)
#   Phase: 낮음 (위상 불일치)
#   CCA r: 낮음 (상관 낮음)
# ##