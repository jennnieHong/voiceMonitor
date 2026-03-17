"""
Voice Tone Monitor - 어조 분석기

평소 목소리의 기준선(Baseline)을 관리하고,
현재 음성과 비교하여 격앙 정도(Agitation Score)를 계산합니다.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from audio_features import AudioFeatures
from config import (
    PITCH_WEIGHT, VOLUME_WEIGHT, SPEED_WEIGHT, SPECTRAL_WEIGHT,
    THRESHOLD_MILD, THRESHOLD_MODERATE, THRESHOLD_HIGH,
    SMOOTHING_WINDOW, CONSECUTIVE_ALERTS,
)


@dataclass
class Baseline:
    """평소 목소리의 기준선 통계"""
    pitch_mean: float = 0.0
    pitch_std: float = 0.0
    rms_mean: float = 0.0
    rms_std: float = 0.0
    speed_mean: float = 0.0
    speed_std: float = 0.0
    spectral_mean: float = 0.0
    spectral_std: float = 0.0
    sample_count: int = 0


@dataclass
class AgitationResult:
    """격앙 분석 결과"""
    score: float                    # 종합 점수 (1.0 = 평소)
    level: str                      # "normal", "mild", "moderate", "high"
    pitch_ratio: float              # 피치 변화율
    volume_ratio: float             # 음량 변화율
    speed_ratio: float              # 속도 변화율
    spectral_ratio: float           # 날카로움 변화율
    should_alert: bool              # 알림 울려야 하는지


class ToneAnalyzer:
    """
    평소 목소리 대비 현재 어조의 변화를 분석합니다.

    사용법:
        analyzer = ToneAnalyzer()

        # 1. 캘리브레이션 단계: 평소 목소리 등록
        for chunk in calibration_chunks:
            analyzer.add_baseline_sample(features)

        analyzer.finalize_baseline()

        # 2. 모니터링 단계: 실시간 비교
        result = analyzer.analyze(current_features)
    """

    def __init__(self):
        self.baseline = Baseline()
        self._calibration_data: dict[str, list[float]] = {
            "pitch": [],
            "rms": [],
            "speed": [],
            "spectral": [],
        }
        self.is_calibrated = False

        # 이동 평균용 버퍼 (아웃라이어 완화)
        self._score_history: deque[float] = deque(maxlen=SMOOTHING_WINDOW)
        self._alert_counter: int = 0  # 연속 임계값 초과 횟수

    def add_baseline_sample(self, features: AudioFeatures) -> None:
        """캘리브레이션 중에 평소 목소리 샘플을 추가합니다."""
        if not features.is_speech:
            return

        self._calibration_data["pitch"].append(features.pitch_mean)
        self._calibration_data["rms"].append(features.rms_energy)
        self._calibration_data["speed"].append(features.speech_rate)
        self._calibration_data["spectral"].append(features.spectral_centroid)

    @property
    def calibration_sample_count(self) -> int:
        """현재까지 수집된 캘리브레이션 샘플 수"""
        return len(self._calibration_data["pitch"])

    def finalize_baseline(self) -> bool:
        """
        캘리브레이션을 완료하고 기준선을 확정합니다.

        Returns:
            True: 성공, False: 샘플 부족
        """
        if self.calibration_sample_count < 3:
            return False

        self.baseline = Baseline(
            pitch_mean=float(np.mean(self._calibration_data["pitch"])),
            pitch_std=float(np.std(self._calibration_data["pitch"])),
            rms_mean=float(np.mean(self._calibration_data["rms"])),
            rms_std=float(np.std(self._calibration_data["rms"])),
            speed_mean=float(np.mean(self._calibration_data["speed"])),
            speed_std=float(np.std(self._calibration_data["speed"])),
            spectral_mean=float(np.mean(self._calibration_data["spectral"])),
            spectral_std=float(np.std(self._calibration_data["spectral"])),
            sample_count=self.calibration_sample_count,
        )

        self.is_calibrated = True
        return True

    def analyze(self, features: AudioFeatures) -> AgitationResult:
        """
        현재 음성 특징을 기준선과 비교하여 격앙 정도를 분석합니다.

        Args:
            features: 현재 오디오 청크의 특징

        Returns:
            AgitationResult: 격앙 분석 결과
        """
        if not self.is_calibrated:
            return AgitationResult(
                score=1.0, level="normal",
                pitch_ratio=1.0, volume_ratio=1.0,
                speed_ratio=1.0, spectral_ratio=1.0,
                should_alert=False,
            )

        if not features.is_speech:
            # 무음 구간은 점수를 낮춰서 정상으로 처리
            self._score_history.append(1.0)
            self._alert_counter = 0
            return AgitationResult(
                score=1.0, level="silent",
                pitch_ratio=1.0, volume_ratio=1.0,
                speed_ratio=1.0, spectral_ratio=1.0,
                should_alert=False,
            )

        # ─── 각 지표별 변화율 계산 ────────────────────────
        pitch_ratio = self._safe_ratio(
            features.pitch_mean, self.baseline.pitch_mean
        )
        volume_ratio = self._safe_ratio(
            features.rms_energy, self.baseline.rms_mean
        )
        speed_ratio = self._safe_ratio(
            features.speech_rate, self.baseline.speed_mean
        )
        spectral_ratio = self._safe_ratio(
            features.spectral_centroid, self.baseline.spectral_mean
        )

        # ─── 종합 점수 계산 (가중 평균) ───────────────────
        raw_score = (
            pitch_ratio * PITCH_WEIGHT +
            volume_ratio * VOLUME_WEIGHT +
            speed_ratio * SPEED_WEIGHT +
            spectral_ratio * SPECTRAL_WEIGHT
        )

        # 이동 평균으로 스무딩
        self._score_history.append(raw_score)
        smoothed_score = float(np.mean(self._score_history))

        # ─── 격앙 수준 판정 ───────────────────────────────
        level = self._classify_level(smoothed_score)

        # ─── 알림 판정 (연속 N회 초과 시에만) ─────────────
        if smoothed_score >= THRESHOLD_MILD:
            self._alert_counter += 1
        else:
            self._alert_counter = max(0, self._alert_counter - 1)

        should_alert = self._alert_counter >= CONSECUTIVE_ALERTS

        return AgitationResult(
            score=round(smoothed_score, 2),
            level=level,
            pitch_ratio=round(pitch_ratio, 2),
            volume_ratio=round(volume_ratio, 2),
            speed_ratio=round(speed_ratio, 2),
            spectral_ratio=round(spectral_ratio, 2),
            should_alert=should_alert,
        )

    @staticmethod
    def _safe_ratio(current: float, baseline: float) -> float:
        """
        현재값 / 기준값 비율을 안전하게 계산합니다.
        기준값이 0이면 1.0을 반환합니다.
        """
        if baseline <= 0 or current <= 0:
            return 1.0
        ratio = current / baseline
        # 극단적인 값 클리핑 (0.5 ~ 3.0)
        return max(0.5, min(3.0, ratio))

    @staticmethod
    def _classify_level(score: float) -> str:
        """점수를 격앙 수준으로 분류합니다."""
        if score >= THRESHOLD_HIGH:
            return "high"
        elif score >= THRESHOLD_MODERATE:
            return "moderate"
        elif score >= THRESHOLD_MILD:
            return "mild"
        else:
            return "normal"
