/* ═══════════════════════════════════════════════════
   Voice Tone Monitor - 프론트엔드 로직
   ═══════════════════════════════════════════════════ */

// ─── DOM 요소 ─────────────────────────────────────
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');
const fileSize = document.getElementById('file-size');
const removeFileBtn = document.getElementById('remove-file');
const analyzeBtn = document.getElementById('analyze-btn');
const calibrationSlider = document.getElementById('calibration-time');
const calibrationValue = document.getElementById('calibration-value');
const retryBtn = document.getElementById('retry-btn');
const errorRetryBtn = document.getElementById('error-retry-btn');

const uploadSection = document.getElementById('upload-section');
const loadingSection = document.getElementById('loading-section');
const resultSection = document.getElementById('result-section');
const errorSection = document.getElementById('error-section');

let selectedFile = null;
let charts = {};

// ─── 파일 선택 / 드래그 앤 드롭 ──────────────────
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

removeFileBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInfo.classList.add('hidden');
    analyzeBtn.classList.add('hidden');
    fileInput.value = '';
});

calibrationSlider.addEventListener('input', (e) => {
    calibrationValue.textContent = e.target.value + '초';
});

analyzeBtn.addEventListener('click', startAnalysis);
retryBtn.addEventListener('click', resetToUpload);
errorRetryBtn.addEventListener('click', resetToUpload);

function handleFile(file) {
    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    fileInfo.classList.remove('hidden');
    analyzeBtn.classList.remove('hidden');
    analyzeBtn.disabled = false;
}

function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ─── 분석 실행 ────────────────────────────────────
async function startAnalysis() {
    if (!selectedFile) return;

    showSection('loading');

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('calibration_sec', calibrationSlider.value);

    try {
        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || '서버 오류가 발생했습니다.');
        }

        renderResults(data);
        showSection('result');

    } catch (error) {
        document.getElementById('error-message').textContent = error.message;
        showSection('error');
    }
}

function showSection(name) {
    uploadSection.classList.add('hidden');
    loadingSection.classList.add('hidden');
    resultSection.classList.add('hidden');
    errorSection.classList.add('hidden');

    const map = {
        upload: uploadSection,
        loading: loadingSection,
        result: resultSection,
        error: errorSection,
    };

    if (map[name]) map[name].classList.remove('hidden');
}

function resetToUpload() {
    selectedFile = null;
    fileInfo.classList.add('hidden');
    analyzeBtn.classList.add('hidden');
    fileInput.value = '';
    destroyCharts();
    showSection('upload');
}

// ─── 결과 렌더링 ──────────────────────────────────
function renderResults(data) {
    destroyCharts();

    const { summary, baseline, timeline, calibration_end, duration } = data;

    // ── 요약 카드 ──
    const avgScore = summary.avg_score;
    document.getElementById('avg-score').textContent = avgScore.toFixed(2);
    const scoreCard = document.getElementById('card-score');
    scoreCard.className = 'summary-card';
    if (avgScore >= 1.8) scoreCard.classList.add('level-high');
    else if (avgScore >= 1.5) scoreCard.classList.add('level-moderate');
    else if (avgScore >= 1.25) scoreCard.classList.add('level-mild');
    else scoreCard.classList.add('level-normal');

    const scoreDesc = avgScore >= 1.8 ? '매우 격앙됨' :
                      avgScore >= 1.5 ? '꽤 격앙됨' :
                      avgScore >= 1.25 ? '약간 격앙됨' : '평소와 비슷';
    document.getElementById('avg-score-desc').textContent = scoreDesc;

    document.getElementById('max-score').textContent = summary.max_score.toFixed(2);
    // 최고점 시각 찾기
    const monitorFrames = timeline.filter(f => f.phase === 'monitoring' && f.is_speech);
    let maxFrame = monitorFrames[0];
    monitorFrames.forEach(f => { if (f.score > (maxFrame?.score || 0)) maxFrame = f; });
    document.getElementById('max-score-time').textContent = maxFrame ? formatTime(maxFrame.time) : '-';

    document.getElementById('alert-count').textContent = summary.alert_count + '회';
    document.getElementById('alert-pct').textContent = `전체의 ${summary.alert_percentage}%`;
    const alertCard = document.getElementById('card-alerts');
    alertCard.className = 'summary-card';
    if (summary.alert_count > 0) alertCard.classList.add('has-alerts');

    document.getElementById('total-duration').textContent = formatTime(summary.total_duration);
    document.getElementById('speech-frames').textContent = `${summary.speech_frames}개 프레임 분석`;

    // ── 기준선 ──
    if (baseline) {
        document.getElementById('bl-pitch').textContent = baseline.pitch_mean + ' Hz';
        document.getElementById('bl-volume').textContent = baseline.rms_mean;
        document.getElementById('bl-speed').textContent = baseline.speed_mean + ' /초';
        document.getElementById('bl-spectral').textContent = baseline.spectral_mean + ' Hz';
    }

    // ── 레벨 분포 ──
    renderDistribution(summary.level_distribution);

    // ── 차트 ──
    renderScoreChart(timeline, calibration_end, duration);
    renderFeatureChart('pitch-chart', timeline, 'pitch_ratio', '피치 변화율', '#a78bfa');
    renderFeatureChart('volume-chart', timeline, 'volume_ratio', '음량 변화율', '#38bdf8');
    renderFeatureChart('speed-chart', timeline, 'speed_ratio', '말속도 변화율', '#34d399');
    renderFeatureChart('spectral-chart', timeline, 'spectral_ratio', '날카로움 변화율', '#fbbf24');
}

function renderDistribution(dist) {
    const container = document.getElementById('dist-bars');
    container.innerHTML = '';

    const levels = [
        { key: 'normal', label: '🟢 평소와 비슷', cls: 'normal' },
        { key: 'mild', label: '🟡 약간 격앙', cls: 'mild' },
        { key: 'moderate', label: '🟠 꽤 격앙', cls: 'moderate' },
        { key: 'high', label: '🔴 매우 격앙', cls: 'high' },
    ];

    levels.forEach(({ key, label, cls }) => {
        const data = dist[key] || { percentage: 0, count: 0 };
        const row = document.createElement('div');
        row.className = 'dist-row';
        row.innerHTML = `
            <span class="dist-label">${label}</span>
            <div class="dist-bar-bg">
                <div class="dist-bar-fill ${cls}" style="width: 0%"></div>
            </div>
            <span class="dist-pct">${data.percentage}%</span>
        `;
        container.appendChild(row);

        // 애니메이션
        requestAnimationFrame(() => {
            requestAnimationFrame(() => {
                row.querySelector('.dist-bar-fill').style.width = data.percentage + '%';
            });
        });
    });
}

// ─── 차트 렌더링 ──────────────────────────────────
function renderScoreChart(timeline, calibrationEnd, duration) {
    const monitorData = timeline.filter(f => f.phase === 'monitoring');

    const labels = monitorData.map(f => formatTime(f.time));
    const scores = monitorData.map(f => f.is_speech ? f.score : null);

    const ctx = document.getElementById('score-chart').getContext('2d');

    // 격앙 구간 하이라이트용 어노테이션
    const annotations = {};
    let alertStart = null;

    monitorData.forEach((f, i) => {
        if (f.should_alert && !alertStart) alertStart = i;
        if (!f.should_alert && alertStart !== null) {
            annotations[`alert_${i}`] = {
                type: 'box',
                xMin: alertStart,
                xMax: i,
                backgroundColor: 'rgba(244, 63, 94, 0.1)',
                borderColor: 'rgba(244, 63, 94, 0.3)',
                borderWidth: 1,
            };
            alertStart = null;
        }
    });

    charts['score'] = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: '격앙 점수',
                data: scores,
                borderColor: '#6384ff',
                backgroundColor: createGradient(ctx, '#6384ff', '#38bdf8'),
                borderWidth: 2,
                fill: true,
                tension: 0.3,
                pointRadius: 0,
                pointHitRadius: 10,
                spanGaps: true,
                segment: {
                    borderColor: (ctx) => {
                        const val = ctx.p1.parsed.y;
                        if (val >= 1.8) return '#f43f5e';
                        if (val >= 1.5) return '#f97316';
                        if (val >= 1.25) return '#fbbf24';
                        return '#6384ff';
                    },
                },
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: 'index',
            },
            plugins: {
                legend: { display: false },
                annotation: { annotations },
                tooltip: {
                    backgroundColor: '#1a2035',
                    borderColor: '#2a3456',
                    borderWidth: 1,
                    titleFont: { family: 'Inter' },
                    bodyFont: { family: 'Inter' },
                    callbacks: {
                        label: (ctx) => `격앙 점수: ${ctx.parsed.y?.toFixed(2) ?? '-'}`,
                    },
                },
            },
            scales: {
                x: {
                    ticks: {
                        color: '#5a6478',
                        font: { size: 10 },
                        maxTicksLimit: 20,
                    },
                    grid: { color: 'rgba(255,255,255,0.04)' },
                },
                y: {
                    min: 0.5,
                    max: 2.5,
                    ticks: { color: '#5a6478', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.04)' },
                },
            },
        },
        plugins: [{
            // 임계값 수평선
            afterDraw: (chart) => {
                const ctx = chart.ctx;
                const yAxis = chart.scales.y;
                const xAxis = chart.scales.x;

                const thresholds = [
                    { val: 1.25, color: 'rgba(251, 191, 36, 0.4)', label: 'Mild' },
                    { val: 1.50, color: 'rgba(249, 115, 22, 0.4)', label: 'Moderate' },
                    { val: 1.80, color: 'rgba(244, 63, 94, 0.4)', label: 'High' },
                ];

                thresholds.forEach(({ val, color, label }) => {
                    const y = yAxis.getPixelForValue(val);
                    ctx.save();
                    ctx.beginPath();
                    ctx.setLineDash([6, 4]);
                    ctx.strokeStyle = color;
                    ctx.lineWidth = 1;
                    ctx.moveTo(xAxis.left, y);
                    ctx.lineTo(xAxis.right, y);
                    ctx.stroke();

                    ctx.fillStyle = color;
                    ctx.font = '10px Inter';
                    ctx.fillText(label, xAxis.right + 4, y + 3);
                    ctx.restore();
                });
            },
        }],
    });
}

function renderFeatureChart(canvasId, timeline, ratioKey, label, color) {
    const monitorData = timeline.filter(f => f.phase === 'monitoring');
    const labels = monitorData.map(f => formatTime(f.time));
    const values = monitorData.map(f => f.is_speech ? f[ratioKey] : null);

    const ctx = document.getElementById(canvasId).getContext('2d');

    charts[canvasId] = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label,
                data: values,
                borderColor: color,
                backgroundColor: createGradient(ctx, color, 'transparent'),
                borderWidth: 1.5,
                fill: true,
                tension: 0.3,
                pointRadius: 0,
                pointHitRadius: 8,
                spanGaps: true,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: '#1a2035',
                    borderColor: '#2a3456',
                    borderWidth: 1,
                    callbacks: {
                        label: (ctx) => {
                            const val = ctx.parsed.y;
                            if (val === null) return '무음';
                            const pct = ((val - 1) * 100).toFixed(1);
                            return `${label}: ${val.toFixed(2)} (${pct > 0 ? '+' : ''}${pct}%)`;
                        },
                    },
                },
            },
            scales: {
                x: {
                    ticks: {
                        color: '#5a6478',
                        font: { size: 9 },
                        maxTicksLimit: 12,
                    },
                    grid: { color: 'rgba(255,255,255,0.03)' },
                },
                y: {
                    min: 0.5,
                    max: 2.5,
                    ticks: { color: '#5a6478', font: { size: 9 } },
                    grid: { color: 'rgba(255,255,255,0.03)' },
                },
            },
        },
        plugins: [{
            // 기준선 (1.0)
            afterDraw: (chart) => {
                const ctx = chart.ctx;
                const yAxis = chart.scales.y;
                const xAxis = chart.scales.x;
                const y = yAxis.getPixelForValue(1.0);

                ctx.save();
                ctx.beginPath();
                ctx.setLineDash([4, 3]);
                ctx.strokeStyle = 'rgba(255,255,255,0.15)';
                ctx.lineWidth = 1;
                ctx.moveTo(xAxis.left, y);
                ctx.lineTo(xAxis.right, y);
                ctx.stroke();

                ctx.fillStyle = 'rgba(255,255,255,0.2)';
                ctx.font = '9px Inter';
                ctx.fillText('기준', xAxis.right + 4, y + 3);
                ctx.restore();
            },
        }],
    });
}

function createGradient(ctx, colorTop, colorBottom) {
    const gradient = ctx.createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, hexToRGBA(colorTop, 0.25));
    gradient.addColorStop(1, hexToRGBA(colorTop, 0.0));
    return gradient;
}

function hexToRGBA(hex, alpha) {
    if (hex === 'transparent') return 'rgba(0,0,0,0)';
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
}

function destroyCharts() {
    Object.values(charts).forEach(c => c.destroy());
    charts = {};
}

// ─── 유틸 ─────────────────────────────────────────
function formatTime(seconds) {
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${m}:${s.toString().padStart(2, '0')}`;
}
