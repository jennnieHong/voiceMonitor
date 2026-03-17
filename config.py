"""
Voice Tone Monitor - 설정값
"""

# ─── 오디오 설정 ───────────────────────────────────────
SAMPLE_RATE = 16000          # 샘플링 레이트 (16kHz - 음성 분석에 적합)
CHUNK_DURATION = 1.0         # 분석 단위 (초) - 1초마다 분석
OVERLAP = 0.5                # 청크 겹침 비율 (50%)
CHANNELS = 1                 # 모노

# ─── 캘리브레이션 설정 ──────────────────────────────────
CALIBRATION_DURATION = 15    # 캘리브레이션 시간 (초) - 평소 목소리 기준선 설정
MIN_CALIBRATION_SAMPLES = 5  # 최소 캘리브레이션 샘플 수

# ─── 감지 임계값 ───────────────────────────────────────
# 각 지표에서 평소 대비 이 비율 이상 변하면 감지
PITCH_WEIGHT = 0.35          # 피치 변화 비중
VOLUME_WEIGHT = 0.25         # 음량 변화 비중
SPEED_WEIGHT = 0.20          # 말하기 속도 비중
SPECTRAL_WEIGHT = 0.20       # 음색(날카로움) 비중

# 격앙 수준 임계값 (1.0 = 평소와 동일)
THRESHOLD_MILD = 1.25        # 약간 격앙 (평소 대비 25% 변화)
THRESHOLD_MODERATE = 1.50    # 중간 격앙 (50% 변화)
THRESHOLD_HIGH = 1.80        # 심하게 격앙 (80% 변화)

# ─── VAD (Voice Activity Detection) ───────────────────
VAD_ENERGY_THRESHOLD = 0.01  # 이 에너지 이하는 무음으로 판단
VAD_MIN_SPEECH_RATIO = 0.3   # 청크에서 발화 구간이 30% 이상이어야 분석

# ─── 이동 평균 ─────────────────────────────────────────
SMOOTHING_WINDOW = 5         # 최근 N개 청크의 이동 평균으로 아웃라이어 완화

# ─── 알림 설정 ─────────────────────────────────────────
ALERT_COOLDOWN = 3.0         # 알림 후 N초간 재알림 방지
CONSECUTIVE_ALERTS = 2       # 연속 N회 임계값 초과 시에만 알림 (오탐 방지)
