import json
import os
from datetime import datetime

import streamlit as st

from src.inference.analyze_video import analyze_video

st.set_page_config(page_title="교통사고 분석 AI", page_icon="🚗", layout="wide")

# Toss-like clean UI
st.markdown(
    """
    <style>
      @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

      :root {
        --bg: #f6f8fb;
        --surface: #ffffff;
        --text: #1f2937;
        --muted: #6b7280;
        --primary: #3182f6;
        --primary-soft: #e9f2ff;
        --line: #e5e7eb;
        --good: #10b981;
        --danger: #ef4444;
      }

      html, body, [class*="css"] {
        font-family: "Pretendard", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }

      .stApp {
        background:
          radial-gradient(1200px 500px at 0% -10%, #e9f2ff 0%, transparent 60%),
          radial-gradient(900px 500px at 100% -20%, #eefcf6 0%, transparent 55%),
          var(--bg);
      }

      .hero {
        background: linear-gradient(145deg, #ffffff 0%, #f8fbff 100%);
        border: 1px solid #e7edf6;
        border-radius: 24px;
        padding: 28px;
        box-shadow: 0 14px 30px rgba(14, 30, 67, 0.06);
        margin-bottom: 16px;
      }

      .hero-title {
        font-size: 30px;
        font-weight: 800;
        color: var(--text);
        margin-bottom: 8px;
      }

      .hero-sub {
        color: var(--muted);
        font-size: 15px;
      }

      .pill {
        display: inline-block;
        background: var(--primary-soft);
        color: var(--primary);
        border: 1px solid #d7e8ff;
        border-radius: 999px;
        font-weight: 700;
        font-size: 12px;
        padding: 5px 11px;
        margin-bottom: 12px;
      }

      .card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 8px 20px rgba(17, 24, 39, 0.04);
        margin-bottom: 14px;
      }

      .card-title {
        font-size: 15px;
        font-weight: 750;
        color: var(--text);
        margin-bottom: 6px;
      }

      .card-sub {
        color: var(--muted);
        font-size: 13px;
      }

      div.stButton > button {
        background: linear-gradient(135deg, #2f80f3 0%, #2469cc 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        height: 44px;
      }

      div.stButton > button:hover {
        filter: brightness(1.03);
      }

      .section-title {
        margin-top: 10px;
        margin-bottom: 10px;
        font-size: 20px;
        font-weight: 780;
        color: #111827;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


upload_dir = "data/uploads"
output_dir = "outputs/videos"
capture_dir = "outputs/captures"
os.makedirs(upload_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)
os.makedirs(capture_dir, exist_ok=True)

st.markdown(
    """
    <div class="hero">
      <div class="pill">AI 사고차 특정 · 과실 추정</div>
      <div class="hero-title">교통사고 영상 분석</div>
      <div class="hero-sub">블랙박스 영상을 업로드하면 사고차 추정, 위험 프레임 캡처, 과실 비율 예측까지 자동으로 분석합니다.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.05, 1.7], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">1) 영상 업로드</div>', unsafe_allow_html=True)
    st.markdown('<div class="card-sub">mp4 영상만 지원합니다.</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("사고 영상 파일", type=["mp4"], label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">2) 분석 민감도</div>', unsafe_allow_html=True)
    danger_distance_px = st.slider(
        "위험 거리 기준 (px)",
        min_value=50,
        max_value=500,
        value=200,
        step=10,
        help="값이 작을수록 가까운 차량 위주로 엄격하게 판단합니다.",
    )
    st.caption("기본값 200px 권장")
    st.markdown('</div>', unsafe_allow_html=True)

    run_clicked = st.button("영상 분석 시작", use_container_width=True, disabled=uploaded_file is None)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">체크리스트</div>', unsafe_allow_html=True)
    st.markdown(
        "- 정면 블랙박스 영상일수록 정확도가 높습니다.\n"
        "- 야간/우천/역광 영상은 오차가 커질 수 있습니다.\n"
        "- 결과는 참고용 추정치이며 법적 판단을 대체하지 않습니다."
    )
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-title">분석 결과</div>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("왼쪽에서 영상을 업로드하면 분석 결과가 여기에 표시됩니다.")


if uploaded_file is not None:
    save_path = os.path.join(upload_dir, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    summary_path = os.path.join(output_dir, f"{os.path.splitext(uploaded_file.name)[0]}_summary.json")

    if run_clicked:
        with st.spinner("AI가 영상을 분석 중입니다..."):
            analyze_video(video_path=save_path, output_dir=output_dir, danger_distance_px=danger_distance_px)
        st.success("분석이 완료되었습니다.")

    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            result = json.load(f)

        accident_car_id = result.get("accident_car_track_id")
        best_event = result.get("best_event")
        fault_result = result.get("fault_result")
        selection_meta = result.get("final_selection_meta") or {}

        st.markdown('<div class="section-title">요약 대시보드</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("사고차 Track", f"{accident_car_id}" if accident_car_id is not None else "미확정")
        c2.metric(
            "사고 시점",
            f"{best_event.get('time_sec', '-'):.2f}s" if isinstance(best_event, dict) and "time_sec" in best_event else "-",
        )

        if fault_result:
            c3.metric("사고차 과실", f"{fault_result.get('accident_car_fault_percent', 0)}%")
            c4.metric("블랙박스차 과실", f"{fault_result.get('blackbox_car_fault_percent', 0)}%")
        else:
            c3.metric("사고차 과실", "-")
            c4.metric("블랙박스차 과실", "-")

        with st.expander("사고차 선택 신뢰도", expanded=False):
            if selection_meta:
                st.write(
                    f"confidence: **{selection_meta.get('confidence', 0)}**, "
                    f"margin: **{selection_meta.get('selection_margin', 0)}**"
                )
                st.json(selection_meta)
            else:
                st.write("신뢰도 메타 정보가 없습니다.")

        st.markdown('<div class="section-title">분석 영상</div>', unsafe_allow_html=True)
        if result.get("output_video_path") and os.path.exists(result["output_video_path"]):
            st.video(result["output_video_path"])

        st.markdown('<div class="section-title">3D 사고 재구성</div>', unsafe_allow_html=True)
        if result.get("simulation_video_path") and os.path.exists(result["simulation_video_path"]):
            st.video(result["simulation_video_path"])

        st.markdown('<div class="section-title">근거 설명</div>', unsafe_allow_html=True)
        if fault_result:
            reason_col, stat_col = st.columns([1.4, 1])
            with reason_col:
                st.markdown("**판단 근거**")
                for reason in fault_result.get("reasons", []):
                    st.write(f"- {reason}")
                st.info(fault_result.get("note", ""))
            with stat_col:
                st.markdown("**운동 특성**")
                st.write(f"방향 변화: {fault_result.get('accident_car_direction_change_deg', 0)}°")
                st.write(f"속도 점수: {fault_result.get('accident_car_speed_score', 0)}")
                st.write(f"접근 점수: {fault_result.get('accident_car_approach_score', 0)}")
        else:
            st.warning("과실 추정 결과를 만들지 못했습니다.")

        st.markdown('<div class="section-title">사고 프레임 캡처</div>', unsafe_allow_html=True)
        capture_paths = result.get("capture_paths", [])
        if capture_paths:
            cols = st.columns(min(3, len(capture_paths)))
            for i, cap_path in enumerate(capture_paths):
                with cols[i % len(cols)]:
                    st.image(cap_path, caption=os.path.basename(cap_path), use_container_width=True)
        else:
            st.write("캡처된 프레임이 없습니다.")

        st.markdown('<div class="section-title">수동 정답 라벨 저장</div>', unsafe_allow_html=True)
        st.caption("모델 개선을 위한 학습 데이터로 누적됩니다.")

        with st.form("label_form"):
            col_a, col_b = st.columns(2)
            with col_a:
                true_id = st.number_input(
                    "실제 사고차 Track ID", min_value=1, step=1, value=accident_car_id or 1
                )
            with col_b:
                default_fault = fault_result.get("accident_car_fault_percent", 50) if fault_result else 50
                true_fault = st.number_input(
                    "실제 사고차 과실 비율 (%)",
                    min_value=0,
                    max_value=100,
                    step=10,
                    value=default_fault,
                    help="예: 70 입력 시 사고차 70%, 블랙박스차 30%",
                )

            submitted = st.form_submit_button("라벨 저장")
            if submitted:
                label_data = {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "video_name": uploaded_file.name,
                    "predicted_id": accident_car_id,
                    "predicted_fault": fault_result.get("accident_car_fault_percent") if fault_result else None,
                    "true_id": true_id,
                    "true_fault": true_fault,
                    "blackbox_true_fault": 100 - true_fault,
                }
                label_file = "data/human_labels.json"

                collected = []
                if os.path.exists(label_file):
                    with open(label_file, "r", encoding="utf-8") as lf:
                        try:
                            collected = json.load(lf)
                        except json.JSONDecodeError:
                            collected = []

                collected.append(label_data)
                with open(label_file, "w", encoding="utf-8") as lf:
                    json.dump(collected, lf, indent=2, ensure_ascii=False)

                st.success(
                    f"저장 완료: {uploaded_file.name} | 사고차 Track {true_id} | 과실 {true_fault}:{100 - true_fault}"
                )

        with st.expander("결과 JSON 보기", expanded=False):
            st.json(result)
