"""
Voice Tone Monitor - 오디오 특징 추출

원시 오디오 데이터에서 다음 특징들을 추출합니다:
  1. 피치 (F0) - 목소리 톤 높낮이
  2. RMS 에너지 - 음량
  3. 말하기 속도 - 음절 밀도 (onset detection)
  4. 스펙트럴 센트로이드 - 소리의 날카로움
  5. 피치 변동성 - 목소리 안정성
"""

import numpy as np
import librosa
from dataclasses import dataclass
from config import SAMPLE_RATE


@dataclass
class AudioFeatures:
    """하나의 오디오 청크에서 추출된 특징들"""
    pitch_mean: float        # 평균 피치 (Hz)
    pitch_std: float         # 피치 변동성
    rms_energy: float        # 평균 음량 (RMS)
    speech_rate: float       # 말하기 속도 (초당 onset 수)
    spectral_centroid: float # 스펙트럴 센트로이드 (날카로움)
    is_speech: bool          # 실제 발화인지 여부 (VAD)

    def to_dict(self) -> dict:
        return {
            "pitch_mean": round(self.pitch_mean, 1),
            "pitch_std": round(self.pitch_std, 1),
            "rms_energy": round(self.rms_energy, 4),
            "speech_rate": round(self.speech_rate, 2),
            "spectral_centroid": round(self.spectral_centroid, 1),
            "is_speech": self.is_speech,
        }


def extract_features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> AudioFeatures:
    """
    오디오 청크에서 특징을 추출합니다.

    Args:
        audio: 1D numpy 배열 (모노 오디오)
        sr: 샘플링 레이트

    Returns:
        AudioFeatures 데이터클래스
    """
    # ─── 0. Voice Activity Detection (VAD) ─────────────
    rms_frames = librosa.feature.rms(y=audio, frame_length=512, hop_length=256)[0]
    speech_frames = rms_frames > 0.01  # 에너지 기준 발화 프레임
    speech_ratio = np.mean(speech_frames)

    is_speech = speech_ratio > 0.3  # 청크의 30% 이상이 발화여야 분석

    if not is_speech:
        return AudioFeatures(
            pitch_mean=0.0,
            pitch_std=0.0,
            rms_energy=float(np.mean(rms_frames)),
            speech_rate=0.0,
            spectral_centroid=0.0,
            is_speech=False,
        )

    # ─── 1. 피치 (F0) 추출 ─────────────────────────────
    pitch_mean, pitch_std = _extract_pitch(audio, sr)

    # ─── 2. RMS 에너지 (음량) ──────────────────────────
    rms_energy = float(np.mean(rms_frames))

    # ─── 3. 말하기 속도 ────────────────────────────────
    speech_rate = _extract_speech_rate(audio, sr)

    # ─── 4. 스펙트럴 센트로이드 (날카로움) ──────────────
    spectral_centroid = _extract_spectral_centroid(audio, sr)

    return AudioFeatures(
        pitch_mean=pitch_mean,
        pitch_std=pitch_std,
        rms_energy=rms_energy,
        speech_rate=speech_rate,
        spectral_centroid=spectral_centroid,
        is_speech=True,
    )


def _extract_pitch(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """
    피치(F0)를 추출합니다.
    librosa.pyin 사용 - 확률적 YIN 알고리즘으로 안정적인 피치 추출
    """
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=50,       # 최소 피치 (남성 저음)
            fmax=500,      # 최대 피치 (여성 고음)
            sr=sr,
            frame_length=2048,
        )

        # voiced (유성음) 구간의 피치만 사용
        f0_voiced = f0[~np.isnan(f0)]

        if len(f0_voiced) == 0:
            return 0.0, 0.0

        return float(np.mean(f0_voiced)), float(np.std(f0_voiced))

    except Exception:
        return 0.0, 0.0


def _extract_speech_rate(audio: np.ndarray, sr: int) -> float:
    """
    말하기 속도를 추정합니다.
    onset detection으로 음절 경계를 탐지하여 초당 음절 수를 계산합니다.
    """
    try:
        # onset 탐지 (에너지 변화가 급격한 지점 = 새 음절 시작)
        onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            units='time',
            backtrack=False,
        )

        duration = len(audio) / sr
        if duration == 0:
            return 0.0

        # 초당 onset 수 = 말하기 속도의 근사치
        return len(onsets) / duration

    except Exception:
        return 0.0


def _extract_spectral_centroid(audio: np.ndarray, sr: int) -> float:
    """
    스펙트럴 센트로이드를 추출합니다.
    높을수록 소리가 "날카롭고 밝다" = 화난 목소리의 특징
    """
    try:
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        return float(np.mean(centroid))
    except Exception:
        return 0.0
