"""
Voice Tone Monitor - 동영상 파일 분석기

동영상(또는 오디오) 파일에서 음성을 추출하고,
전체 구간에 대해 어조 변화를 분석합니다.

결과:
    - 시간별 격앙 점수 타임라인
    - 각 특징(피치, 음량, 속도, 날카로움)의 시간 변화
    - 격앙 감지 구간 하이라이트
"""

import numpy as np
import librosa
from dataclasses import dataclass
from audio_features import extract_features, AudioFeatures
from tone_analyzer import ToneAnalyzer, AgitationResult
from config import (
    SAMPLE_RATE, CHUNK_DURATION, CALIBRATION_DURATION,
)


@dataclass
class AnalysisFrame:
    """하나의 시간 프레임 분석 결과"""
    time_sec: float
    features: AudioFeatures
    result: AgitationResult | None  # 캘리브레이션 중에는 None


@dataclass
class VideoAnalysisResult:
    """전체 동영상 분석 결과"""
    duration: float                      # 전체 길이 (초)
    frames: list[AnalysisFrame]          # 프레임별 분석 결과
    calibration_end_time: float          # 캘리브레이션 종료 시점
    baseline_info: dict                  # 기준선 정보
    summary: dict                        # 요약 통계


def analyze_video(file_path: str, calibration_sec: float = None) -> VideoAnalysisResult:
    """
    동영상/오디오 파일을 분석합니다.

    Args:
        file_path: 동영상 또는 오디오 파일 경로
        calibration_sec: 캘리브레이션 구간 (초). None이면 config 기본값 사용.

    Returns:
        VideoAnalysisResult: 전체 분석 결과
    """
    if calibration_sec is None:
        calibration_sec = CALIBRATION_DURATION

    # ─── 1. 오디오 로드 ────────────────────────────────
    # librosa는 ffmpeg가 설치되어 있으면 동영상에서 오디오를 자동 추출
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    duration = len(audio) / sr

    # ─── 2. 청크 단위로 분할 ───────────────────────────
    chunk_samples = int(sr * CHUNK_DURATION)
    hop_samples = chunk_samples // 2  # 50% 오버랩

    frames: list[AnalysisFrame] = []
    analyzer = ToneAnalyzer()
    calibration_done = False
    calibration_end_time = calibration_sec

    for start in range(0, len(audio) - chunk_samples, hop_samples):
        chunk = audio[start:start + chunk_samples]
        time_sec = start / sr

        # 특징 추출
        features = extract_features(chunk, sr)

        # ─── 캘리브레이션 구간 ─────────────────────────
        if time_sec < calibration_sec:
            if features.is_speech:
                analyzer.add_baseline_sample(features)
            frames.append(AnalysisFrame(
                time_sec=round(time_sec, 2),
                features=features,
                result=None,  # 캘리브레이션 중
            ))
            continue

        # 캘리브레이션 → 모니터링 전환
        if not calibration_done:
            success = analyzer.finalize_baseline()
            if not success:
                # 아직 캘리브레이션 샘플이 부족하면 계속 수집
                if features.is_speech:
                    analyzer.add_baseline_sample(features)
                calibration_end_time = time_sec
                frames.append(AnalysisFrame(
                    time_sec=round(time_sec, 2),
                    features=features,
                    result=None,
                ))
                continue
            calibration_done = True
            calibration_end_time = time_sec

        # ─── 모니터링 구간 ─────────────────────────────
        result = analyzer.analyze(features)
        frames.append(AnalysisFrame(
            time_sec=round(time_sec, 2),
            features=features,
            result=result,
        ))

    # ─── 3. 기준선 정보 ────────────────────────────────
    baseline_info = {}
    if analyzer.is_calibrated:
        b = analyzer.baseline
        baseline_info = {
            "pitch_mean": round(b.pitch_mean, 1),
            "rms_mean": round(b.rms_mean, 4),
            "speed_mean": round(b.speed_mean, 2),
            "spectral_mean": round(b.spectral_mean, 1),
            "sample_count": b.sample_count,
        }

    # ─── 4. 요약 통계 ─────────────────────────────────
    summary = _compute_summary(frames, duration)

    return VideoAnalysisResult(
        duration=round(duration, 2),
        frames=frames,
        calibration_end_time=round(calibration_end_time, 2),
        baseline_info=baseline_info,
        summary=summary,
    )


def _compute_summary(frames: list[AnalysisFrame], duration: float) -> dict:
    """분석 결과 요약 통계를 계산합니다."""
    monitoring_frames = [f for f in frames if f.result is not None]
    speech_frames = [f for f in monitoring_frames if f.result.level != "silent"]

    if not speech_frames:
        return {
            "total_duration": round(duration, 1),
            "speech_duration": 0,
            "avg_score": 1.0,
            "max_score": 1.0,
            "alert_count": 0,
            "alert_percentage": 0,
            "level_distribution": {},
        }

    scores = [f.result.score for f in speech_frames]
    levels = [f.result.level for f in speech_frames]

    # 레벨별 분포
    level_dist = {}
    for level in ["normal", "mild", "moderate", "high"]:
        count = levels.count(level)
        pct = count / len(levels) * 100 if levels else 0
        level_dist[level] = {"count": count, "percentage": round(pct, 1)}

    # 알림 구간
    alert_frames = [f for f in speech_frames if f.result.should_alert]

    return {
        "total_duration": round(duration, 1),
        "speech_frames": len(speech_frames),
        "avg_score": round(float(np.mean(scores)), 2),
        "max_score": round(float(np.max(scores)), 2),
        "min_score": round(float(np.min(scores)), 2),
        "alert_count": len(alert_frames),
        "alert_percentage": round(len(alert_frames) / len(speech_frames) * 100, 1),
        "level_distribution": level_dist,
    }


def result_to_json(result: VideoAnalysisResult) -> dict:
    """분석 결과를 JSON 직렬화 가능한 dict로 변환합니다."""
    timeline = []
    for frame in result.frames:
        entry = {
            "time": frame.time_sec,
            "is_speech": frame.features.is_speech,
            "pitch": round(frame.features.pitch_mean, 1),
            "volume": round(frame.features.rms_energy, 4),
            "speed": round(frame.features.speech_rate, 2),
            "spectral": round(frame.features.spectral_centroid, 1),
        }

        if frame.result is not None:
            entry["score"] = frame.result.score
            entry["level"] = frame.result.level
            entry["pitch_ratio"] = frame.result.pitch_ratio
            entry["volume_ratio"] = frame.result.volume_ratio
            entry["speed_ratio"] = frame.result.speed_ratio
            entry["spectral_ratio"] = frame.result.spectral_ratio
            entry["should_alert"] = frame.result.should_alert
            entry["phase"] = "monitoring"
        else:
            entry["phase"] = "calibration"

        timeline.append(entry)

    return {
        "duration": result.duration,
        "calibration_end": result.calibration_end_time,
        "baseline": result.baseline_info,
        "summary": result.summary,
        "timeline": timeline,
    }
