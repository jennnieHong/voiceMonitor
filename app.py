"""
Voice Tone Monitor - 웹 테스트 서버

동영상을 업로드하면 음성 어조를 분석하여
시각적으로 결과를 보여주는 웹 인터페이스입니다.
"""

import os
import json
import tempfile
from flask import Flask, request, jsonify, render_template, send_from_directory
from video_analyzer import analyze_video, result_to_json
from config import CALIBRATION_DURATION

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB 제한

# 업로드 임시 폴더
UPLOAD_FOLDER = os.path.join(tempfile.gettempdir(), "voice_monitor_uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv", "webm",  # 동영상
    "mp3", "wav", "ogg", "flac", "m4a",  # 오디오
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """동영상/오디오 파일을 분석합니다."""

    # 파일 검증
    if "file" not in request.files:
        return jsonify({"error": "파일이 없습니다."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "파일이 선택되지 않았습니다."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"지원하지 않는 파일 형식입니다. 지원: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    # 캘리브레이션 시간 (프론트에서 지정 가능)
    calibration_sec = request.form.get("calibration_sec", CALIBRATION_DURATION, type=float)

    # 임시 파일로 저장
    ext = file.filename.rsplit(".", 1)[1].lower()
    temp_path = os.path.join(UPLOAD_FOLDER, f"upload.{ext}")
    file.save(temp_path)

    try:
        # 분석 실행
        result = analyze_video(temp_path, calibration_sec=calibration_sec)
        response = result_to_json(result)
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"분석 중 오류 발생: {str(e)}"}), 500

    finally:
        # 임시 파일 정리
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    print("\n🎙️  Voice Tone Monitor - 웹 테스트 서버")
    print("   http://localhost:5000 에서 접속하세요\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
