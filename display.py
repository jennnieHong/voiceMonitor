"""
Voice Tone Monitor - 터미널 시각화

Rich 라이브러리를 사용하여 실시간 어조 모니터링 상태를
터미널에 보기 좋게 표시합니다.
"""

import os
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.layout import Layout
from rich.live import Live
from rich.progress import BarColumn, Progress, TextColumn
from audio_features import AudioFeatures
from tone_analyzer import AgitationResult, Baseline
from config import THRESHOLD_MILD, THRESHOLD_MODERATE, THRESHOLD_HIGH


console = Console()

# 격앙 수준별 색상
LEVEL_STYLES = {
    "normal": ("green", "🟢"),
    "mild": ("yellow", "🟡"),
    "moderate": ("dark_orange", "🟠"),
    "high": ("red", "🔴"),
    "silent": ("dim", "⚪"),
}


def render_calibration_status(
    elapsed: float, total: float, sample_count: int
) -> Panel:
    """캘리브레이션 진행 상태를 표시합니다."""
    progress_pct = min(elapsed / total * 100, 100)
    bar_width = 30
    filled = int(bar_width * progress_pct / 100)
    bar = "█" * filled + "░" * (bar_width - filled)

    content = Text()
    content.append("🎙️  캘리브레이션 중 - 평소처럼 대화해 주세요\n\n", style="bold cyan")
    content.append(f"   진행: [{bar}] {progress_pct:.0f}%\n", style="white")
    content.append(f"   경과: {elapsed:.1f}초 / {total:.0f}초\n", style="white")
    content.append(f"   수집된 음성 샘플: {sample_count}개\n\n", style="white")
    content.append("   💡 팁: 평소 톤으로 자연스럽게 말해주세요.\n", style="dim")
    content.append("      뉴스 읽기, 혼잣말 등 아무 말이나 괜찮습니다.", style="dim")

    return Panel(
        content, title="[bold cyan]🔧 캘리브레이션[/]",
        border_style="cyan", width=60, padding=(1, 2),
    )


def render_baseline_info(baseline: Baseline) -> Panel:
    """확정된 기준선 정보를 표시합니다."""
    table = Table(show_header=True, header_style="bold cyan", width=50)
    table.add_column("지표", style="white", width=20)
    table.add_column("평소 기준값", style="green", justify="right", width=15)

    table.add_row("🎵 평균 피치", f"{baseline.pitch_mean:.1f} Hz")
    table.add_row("🔊 평균 음량", f"{baseline.rms_mean:.4f}")
    table.add_row("🏃 말하기 속도", f"{baseline.speed_mean:.2f} /초")
    table.add_row("📐 스펙트럴", f"{baseline.spectral_mean:.1f} Hz")
    table.add_row("📊 샘플 수", f"{baseline.sample_count}개")

    return Panel(
        table, title="[bold green]✅ 기준선 확정[/]",
        border_style="green", width=60, padding=(1, 2),
    )


def render_monitoring(
    result: AgitationResult, features: AudioFeatures, baseline: Baseline
) -> Panel:
    """실시간 모니터링 화면을 렌더링합니다."""
    level_color, level_icon = LEVEL_STYLES.get(result.level, ("white", "⚪"))

    content = Text()

    # ─── 상단: 격앙 수준 표시 ──────────────────────────
    level_text = {
        "normal": "평소와 비슷해요",
        "mild": "톤이 약간 올라가고 있어요",
        "moderate": "꽤 격앙되어 있어요!",
        "high": "많이 격앙되어 있어요!!",
        "silent": "(말하고 있지 않음)",
    }.get(result.level, "")

    content.append(f"\n   {level_icon} ", style="bold")
    content.append(f"{level_text}\n", style=f"bold {level_color}")

    # ─── 격앙 점수 바 ─────────────────────────────────
    score_bar = _make_score_bar(result.score, 40)
    content.append(f"\n   종합 점수: {score_bar}  ", style="white")
    content.append(f"{result.score:.2f}", style=f"bold {level_color}")
    content.append("\n")

    # ─── 개별 지표 비교 ───────────────────────────────
    content.append("\n   ─── 평소 대비 변화율 ───\n\n", style="dim")

    indicators = [
        ("🎵 피치 (톤)", result.pitch_ratio, features.pitch_mean, baseline.pitch_mean, "Hz"),
        ("🔊 음량", result.volume_ratio, features.rms_energy, baseline.rms_mean, ""),
        ("🏃 말속도", result.speed_ratio, features.speech_rate, baseline.speed_mean, "/초"),
        ("📐 날카로움", result.spectral_ratio, features.spectral_centroid, baseline.spectral_mean, "Hz"),
    ]

    for name, ratio, current, base, unit in indicators:
        ratio_color = _ratio_color(ratio)
        change_pct = (ratio - 1.0) * 100
        direction = "▲" if change_pct > 0 else "▼" if change_pct < 0 else "─"
        bar = _make_ratio_bar(ratio, 15)

        content.append(f"   {name:<12} ", style="white")
        content.append(f"{bar} ", style="white")
        content.append(f"{direction}{abs(change_pct):>5.1f}%", style=f"bold {ratio_color}")
        if features.is_speech:
            content.append(f"  ({current:.1f}{unit})", style="dim")
        content.append("\n")

    # ─── 알림 상태 ────────────────────────────────────
    content.append("\n")
    if result.should_alert:
        content.append("   ⚡ 진동 알림 ON ", style="bold red on white")
        content.append(" (IoT 디바이스에서 진동이 울립니다)\n", style="red")
    else:
        content.append("   진동 알림: 대기 중\n", style="dim")

    return Panel(
        content, title=f"[bold {level_color}]🎙️ 실시간 어조 모니터링[/]",
        border_style=level_color, width=64, padding=(0, 1),
    )


def _make_score_bar(score: float, width: int) -> str:
    """격앙 점수에 따른 프로그레스 바를 생성합니다."""
    # score 범위: 0.5 ~ 2.5 를 바에 매핑
    normalized = min(max((score - 0.5) / 2.0, 0), 1.0)
    filled = int(width * normalized)

    bar = ""
    for i in range(width):
        pos = i / width
        if i < filled:
            if pos < 0.375:     # ~1.25 구간
                bar += "█"
            elif pos < 0.5:     # ~1.5 구간
                bar += "█"
            elif pos < 0.65:    # ~1.8 구간
                bar += "█"
            else:
                bar += "█"
        else:
            bar += "░"

    return f"[{bar}]"


def _make_ratio_bar(ratio: float, width: int) -> str:
    """개별 지표의 변화율 바를 생성합니다."""
    # 1.0이 중앙, 0.5~2.0 범위
    center = width // 2
    normalized = min(max((ratio - 0.5) / 1.5, 0), 1.0)
    pos = int(width * normalized)

    bar = list("─" * width)
    bar[center] = "│"  # 기준선 (1.0)

    if pos <= center:
        for i in range(pos, center):
            bar[i] = "◄"
    else:
        for i in range(center + 1, min(pos + 1, width)):
            bar[i] = "►"

    return "[" + "".join(bar) + "]"


def _ratio_color(ratio: float) -> str:
    """변화율에 따른 색상을 반환합니다."""
    if ratio >= 1.5:
        return "red"
    elif ratio >= 1.3:
        return "dark_orange"
    elif ratio >= 1.15:
        return "yellow"
    else:
        return "green"


def print_header():
    """프로그램 시작 헤더를 표시합니다."""
    os.system("cls" if os.name == "nt" else "clear")
    header = Text()
    header.append("╔══════════════════════════════════════════════════╗\n", style="bold cyan")
    header.append("║       🎙️  Voice Tone Monitor v1.0              ║\n", style="bold cyan")
    header.append("║       내 어조 변화를 실시간으로 감지합니다       ║\n", style="bold cyan")
    header.append("╚══════════════════════════════════════════════════╝\n", style="bold cyan")
    console.print(header)


def print_device_list(devices: list) -> None:
    """사용 가능한 오디오 디바이스 목록을 표시합니다."""
    table = Table(title="🎤 입력 디바이스 목록", show_header=True)
    table.add_column("번호", style="cyan", width=6)
    table.add_column("이름", style="white", width=45)
    table.add_column("채널", justify="right", width=6)

    for i, dev in enumerate(devices):
        table.add_row(str(i), dev["name"], str(dev["channels"]))

    console.print(table)
