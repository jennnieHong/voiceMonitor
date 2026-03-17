"""
Voice Tone Monitor - 메인 실행 파일

실시간 마이크 입력을 받아 어조 변화를 감지합니다.

사용법:
    python main.py

흐름:
    1. 오디오 디바이스 선택
    2. 캘리브레이션 (15초 - 평소 목소리 등록)
    3. 실시간 모니터링 시작
    4. 어조 변화 감지 시 알림 (터미널 + 시뮬레이션 진동)
"""

import sys
import time
import threading
import numpy as np
import sounddevice as sd
from collections import deque

from config import (
    SAMPLE_RATE, CHUNK_DURATION, CHANNELS,
    CALIBRATION_DURATION, MIN_CALIBRATION_SAMPLES,
)
from audio_features import extract_features, AudioFeatures
from tone_analyzer import ToneAnalyzer, AgitationResult
from display import (
    console, print_header, print_device_list,
    render_calibration_status, render_baseline_info,
    render_monitoring,
)
from rich.live import Live


class VoiceToneMonitor:
    """실시간 음성 어조 모니터링 시스템"""

    def __init__(self, device_id: int | None = None):
        self.device_id = device_id
        self.analyzer = ToneAnalyzer()
        self.is_running = False

        # 오디오 버퍼
        self._audio_buffer = deque(maxlen=int(SAMPLE_RATE * CHUNK_DURATION * 2))
        self._latest_features: AudioFeatures | None = None
        self._latest_result: AgitationResult | None = None
        self._lock = threading.Lock()

    def start(self):
        """모니터링 시작 (메인 진입점)"""
        print_header()

        # 1. 디바이스 선택
        self._select_device()

        # 2. 캘리브레이션
        console.print("\n[bold cyan]📋 사용 방법:[/]")
        console.print("   1. 캘리브레이션 동안 평소 톤으로 대화해 주세요 (15초)")
        console.print("   2. 이후 자유롭게 대화하면 어조 변화를 감지합니다")
        console.print("   3. [bold]Ctrl+C[/]로 종료\n")

        input("   준비되면 Enter를 눌러주세요... ")

        self._run_calibration()

        # 3. 모니터링
        self._run_monitoring()

    def _select_device(self):
        """입력 오디오 디바이스를 선택합니다."""
        devices = sd.query_devices()
        input_devices = []

        for i, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                input_devices.append({
                    "id": i,
                    "name": dev["name"],
                    "channels": dev["max_input_channels"],
                })

        if not input_devices:
            console.print("[bold red]❌ 입력 가능한 마이크를 찾을 수 없습니다![/]")
            sys.exit(1)

        print_device_list(input_devices)

        # 기본 디바이스 사용 또는 선택
        default = sd.default.device[0]
        console.print(f"\n   기본 디바이스: [cyan]{default}[/]")

        choice = input(f"   디바이스 번호를 입력하세요 (Enter = 기본값 {default}): ").strip()

        if choice == "":
            self.device_id = default
        else:
            try:
                self.device_id = int(choice)
            except ValueError:
                self.device_id = default

        dev_name = sd.query_devices(self.device_id)["name"]
        console.print(f"   [green]✓ 선택: [{self.device_id}] {dev_name}[/]\n")

    def _audio_callback(self, indata, frames, time_info, status):
        """sounddevice 콜백: 마이크 입력을 버퍼에 저장"""
        if status:
            pass  # 오버플로우 등 무시
        audio_data = indata[:, 0].copy()  # 모노 채널
        with self._lock:
            self._audio_buffer.extend(audio_data)

    def _get_audio_chunk(self) -> np.ndarray | None:
        """버퍼에서 분석용 오디오 청크를 가져옵니다."""
        chunk_samples = int(SAMPLE_RATE * CHUNK_DURATION)
        with self._lock:
            if len(self._audio_buffer) < chunk_samples:
                return None
            chunk = np.array(list(self._audio_buffer)[-chunk_samples:])
        return chunk.astype(np.float32)

    def _run_calibration(self):
        """캘리브레이션 단계: 평소 목소리 기준선을 설정합니다."""
        console.print("[bold cyan]🔧 캘리브레이션을 시작합니다...[/]\n")

        start_time = time.time()

        # 오디오 스트림 시작
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            device=self.device_id,
            callback=self._audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1),
        )

        with stream, Live(console=console, refresh_per_second=4) as live:
            while True:
                elapsed = time.time() - start_time

                # 캘리브레이션 시간 종료 확인
                if elapsed >= CALIBRATION_DURATION:
                    if self.analyzer.calibration_sample_count >= MIN_CALIBRATION_SAMPLES:
                        break
                    # 샘플 부족하면 연장
                    console.print("[yellow]   ⚠ 음성 샘플이 부족합니다. 계속 말씀해 주세요...[/]")

                # 오디오 청크 분석
                chunk = self._get_audio_chunk()
                if chunk is not None:
                    features = extract_features(chunk, SAMPLE_RATE)
                    if features.is_speech:
                        self.analyzer.add_baseline_sample(features)

                # 화면 업데이트
                live.update(render_calibration_status(
                    elapsed, CALIBRATION_DURATION,
                    self.analyzer.calibration_sample_count,
                ))

                time.sleep(0.25)

        # 기준선 확정
        success = self.analyzer.finalize_baseline()
        if not success:
            console.print("[bold red]❌ 캘리브레이션 실패: 충분한 음성을 감지하지 못했습니다.[/]")
            console.print("[yellow]   마이크가 제대로 작동하는지 확인해 주세요.[/]")
            sys.exit(1)

        console.print()
        console.print(render_baseline_info(self.analyzer.baseline))
        console.print()
        time.sleep(2)

    def _run_monitoring(self):
        """실시간 모니터링 단계"""
        console.print("[bold green]🚀 모니터링을 시작합니다! (Ctrl+C로 종료)[/]\n")
        time.sleep(1)

        self.is_running = True

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            device=self.device_id,
            callback=self._audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1),
        )

        try:
            with stream, Live(console=console, refresh_per_second=4) as live:
                while self.is_running:
                    chunk = self._get_audio_chunk()
                    if chunk is not None:
                        # 특징 추출
                        features = extract_features(chunk, SAMPLE_RATE)

                        # 어조 분석
                        result = self.analyzer.analyze(features)

                        # 알림 처리
                        if result.should_alert:
                            self._trigger_alert(result)

                        # 화면 업데이트
                        live.update(render_monitoring(
                            result, features, self.analyzer.baseline,
                        ))

                        self._latest_features = features
                        self._latest_result = result

                    time.sleep(0.25)

        except KeyboardInterrupt:
            self.is_running = False
            console.print("\n\n[bold cyan]👋 모니터링을 종료합니다.[/]")
            self._print_summary()

    def _trigger_alert(self, result: AgitationResult):
        """
        알림을 트리거합니다.
        프로토타입에서는 터미널 경고 + 비프음으로 시뮬레이션합니다.
        실제 IoT에서는 BLE/MQTT를 통해 진동 모터를 작동시킵니다.
        """
        # 터미널 비프음 (시뮬레이션)
        try:
            print("\a", end="", flush=True)  # 시스템 비프음
        except Exception:
            pass

    def _print_summary(self):
        """종료 시 세션 요약을 표시합니다."""
        console.print("\n[bold]📊 세션 요약[/]")
        console.print(f"   기준 피치: {self.analyzer.baseline.pitch_mean:.1f} Hz")
        console.print(f"   기준 음량: {self.analyzer.baseline.rms_mean:.4f}")
        console.print(f"   기준 말속도: {self.analyzer.baseline.speed_mean:.2f} /초")
        console.print("[dim]   이 기준선은 다음 실행 시 다시 캘리브레이션합니다.[/]\n")


def main():
    """메인 함수"""
    try:
        monitor = VoiceToneMonitor()
        monitor.start()
    except Exception as e:
        console.print(f"[bold red]❌ 오류 발생: {e}[/]")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
