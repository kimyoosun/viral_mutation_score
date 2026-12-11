import os
import time
import base64
import subprocess
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Page Configuration ---
st.set_page_config(
    page_title="IIFA 위험 바이러스 변이 예측 모델 (Live 4090)",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_IO_DIR = os.path.join(BASE_DIR, "remote_io")
os.makedirs(LOCAL_IO_DIR, exist_ok=True)

REMOTE_HOST_EXEC = "mooo4090"
REMOTE_HOST_SCP = "mooo4090-yoosun"
REMOTE_PYTHON = "/home/mooolab/anaconda3/envs/pairformer/bin/python"
REMOTE_SCRIPT = "/mnt/mooo/yoosun/army/viral-escape-plm/dashboard/remote_infer.py"
REMOTE_RUN_DIR = "/mnt/mooo/yoosun/army/viral-escape-plm/dashboard/remote_runs/mac_live_run"

# --- Custom Styling (Single-Screen MacBook Fullscreen 3-Column Layout) ---
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Pretendard", sans-serif;
    }

    header[data-testid="stHeader"] {
        display: none !important;
    }

    .block-container {
        padding-top: 0.35rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.8rem !important;
        padding-right: 1.8rem !important;
        max-width: 100% !important;
    }

    div[data-testid="stVerticalBlock"] {
        gap: 0.55rem !important;
    }

    .top-header-bar {
        width: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 2px 12px 10px 12px;
        margin: -6px 0 6px 0;
        border-bottom: 2px solid #1A202C;
        box-sizing: border-box;
        gap: 4px;
    }

    .top-header-main {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 18px;
        width: 100%;
    }
    
    .main-title {
        font-size: clamp(2.15rem, 3.1vw, 2.85rem);
        font-weight: 800;
        color: #1A202C;
        letter-spacing: 0.05em;
        line-height: 1.15;
        margin: 0;
        padding: 0;
        white-space: nowrap;
    }
    
    .sub-title {
        font-size: 0.98rem;
        font-weight: 500;
        color: #4A5568;
        line-height: 1.25;
        margin: 0;
        padding: 0;
        text-align: center;
    }
    
    .sub-header {
        font-size: 1.24rem;
        font-weight: 700;
        color: #1A202C;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 7px;
        margin-bottom: 12px;
    }
    
    .metric-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        margin-bottom: 10px;
    }
    
    .metric-card {
        background: rgba(0, 0, 0, 0.015);
        border: 1px solid rgba(0, 0, 0, 0.06);
        border-radius: 10px;
        padding: 8px 6px;
        text-align: center;
    }
    
    .metric-value {
        font-size: 1.12rem;
        font-weight: 800;
        color: #1A202C;
        line-height: 1.2;
    }
    
    .metric-label {
        font-size: 0.72rem;
        color: #718096;
        margin-top: 2px;
        font-weight: 600;
    }

    .seq-scanner-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
    }

    .seq-scanner-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
        flex-wrap: wrap;
        gap: 6px;
    }

    .seq-scanner-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #1A202C;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    .seq-legend {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 0.74rem;
        color: #4A5568;
    }

    .seq-grid-box {
        font-family: 'JetBrains Mono', monospace;
        background: #F8FAFC;
        border: 1px solid #EDF2F7;
        border-radius: 8px;
        padding: 10px 10px;
        max-height: 430px;
        overflow-y: auto;
        font-size: 0.76rem;
    }

    .seq-row {
        display: grid;
        grid-template-columns: 32px repeat(30, 1fr);
        align-items: center;
        margin-bottom: 4px;
        line-height: 1.45;
    }

    .seq-pos-label {
        font-size: 0.66rem;
        color: #A0AEC0;
        font-weight: 600;
        text-align: left;
    }

    .aa-cell {
        display: inline-block;
        position: relative;
        text-align: center;
        font-weight: 500;
        color: #2D3748;
        border-radius: 3px;
        padding: 1px 0;
        transition: all 0.15s ease;
    }

    .aa-unscanned {
        color: #CBD5E0;
    }

    .aa-cursor {
        background: #1A202C;
        color: #FFFFFF;
        font-weight: 700;
    }

    .aa-hotspot {
        background: #FFF5F5;
        color: #C53030;
        font-weight: 800;
        border: 1px solid #FEB2B2;
        box-shadow: 0 1px 3px rgba(229, 62, 62, 0.2);
        cursor: pointer;
    }

    .aa-hotspot:hover, .aa-hotspot.seq-hovered-red {
        background: #E53E3E !important;
        color: #FFFFFF !important;
        border-color: #C53030 !important;
        transform: scale(1.28);
        z-index: 10;
        box-shadow: 0 0 8px rgba(229, 62, 62, 0.85) !important;
    }

    .red-dot {
        position: absolute;
        top: -5px;
        left: 50%;
        transform: translateX(-50%);
        width: 5px;
        height: 5px;
        background-color: #E53E3E;
        border-radius: 50%;
        box-shadow: 0 0 5px rgba(229, 62, 62, 0.9);
    }

    .hotspot-pills-wrap {
        margin-top: 9px;
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        align-items: center;
    }

    .hotspot-pill {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        background: #FFF5F5;
        border: 1px solid #FEB2B2;
        color: #9B2C2C;
        font-size: 0.70rem;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        cursor: pointer;
        transition: all 0.15s ease;
    }

    .hotspot-pill:hover, .hotspot-pill.seq-hovered-red {
        background: #E53E3E !important;
        color: #FFFFFF !important;
        border-color: #C53030 !important;
        box-shadow: 0 2px 6px rgba(229, 62, 62, 0.5);
        transform: translateY(-1px);
    }

    .hotspot-pill:hover .hotspot-pill-dot, .hotspot-pill.seq-hovered-red .hotspot-pill-dot {
        background: #FFFFFF !important;
    }

    .hotspot-pill-dot {
        width: 6px;
        height: 6px;
        background: #E53E3E;
        border-radius: 50%;
        display: inline-block;
    }

    .top15-chart-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px 14px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.02);
    }

    .top15-legend {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
        font-size: 0.74rem;
        color: #4A5568;
        flex-wrap: wrap;
    }

    .top15-legend-item {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-weight: 600;
    }

    .top15-swatch {
        width: 10px;
        height: 10px;
        border-radius: 2px;
        display: inline-block;
    }

    .top15-bar-row {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 3.5px 6px;
        border-radius: 6px;
        margin-bottom: 3px;
        transition: all 0.15s ease;
        cursor: pointer;
    }

    .top15-label {
        width: 56px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 700;
        color: #2D3748;
        text-align: right;
        flex-shrink: 0;
        transition: all 0.15s ease;
    }

    .top15-track {
        flex: 1;
        height: 18px;
        background: #F7FAFC;
        border-radius: 5px;
        position: relative;
        overflow: hidden;
        border: 1px solid #EDF2F7;
    }

    .top15-fill {
        height: 100%;
        border-radius: 4px;
        transition: background-color 0.15s ease, box-shadow 0.15s ease;
    }

    .top15-fill.interface-bar {
        background-color: #1A202C;
    }

    .top15-fill.non-interface-bar {
        background-color: #A0AEC0;
    }

    .top15-score-val {
        width: 58px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        color: #4A5568;
        text-align: right;
        flex-shrink: 0;
        transition: all 0.15s ease;
    }

    .top15-bar-row:hover,
    .top15-bar-row.bar-hovered-red {
        background: #FFF5F5 !important;
        box-shadow: 0 2px 8px rgba(229, 62, 62, 0.18);
        transform: translateX(2px);
    }

    .top15-bar-row:hover .top15-fill,
    .top15-bar-row.bar-hovered-red .top15-fill {
        background-color: #E53E3E !important;
        box-shadow: 0 0 10px rgba(229, 62, 62, 0.75) !important;
    }

    .top15-bar-row:hover .top15-label,
    .top15-bar-row.bar-hovered-red .top15-label,
    .top15-bar-row:hover .top15-score-val,
    .top15-bar-row.bar-hovered-red .top15-score-val {
        color: #C53030 !important;
        font-weight: 800 !important;
    }
    
    div.stButton > button {
        width: 100%;
        background: #1A202C;
        color: white;
        height: 2.85em;
        font-size: 15px;
        font-weight: bold;
        border-radius: 10px;
        border: none;
        box-shadow: 0px 4px 12px rgba(26, 32, 44, 0.15);
        transition: all 0.2s ease;
    }
    
    div.stButton > button:hover {
        background: #2D3748;
        color: white;
    }
</style>
""",
    unsafe_allow_html=True,
)


AA_KO_NAMES = {
    "A": "알라닌(A)",
    "R": "아르기닌(R)",
    "N": "아스파라긴(N)",
    "D": "아스파르트산(D)",
    "C": "시스테인(C)",
    "Q": "글루타민(Q)",
    "E": "글루탐산(E)",
    "G": "글리신(G)",
    "H": "히스티딘(H)",
    "I": "이소류신(I)",
    "L": "류신(L)",
    "K": "라이신(K)",
    "M": "메티오닌(M)",
    "F": "페닐알라닌(F)",
    "P": "프롤린(P)",
    "S": "세린(S)",
    "T": "트레오닌(T)",
    "W": "트립토판(W)",
    "Y": "티로신(Y)",
    "V": "발린(V)",
    "-": "결실(-)",
}


def format_aa_change_ko(wt_aa, mut_aa):
    w_ko = AA_KO_NAMES.get(str(wt_aa), str(wt_aa))
    m_ko = AA_KO_NAMES.get(str(mut_aa), str(mut_aa))
    return f"{w_ko} → {m_ko}"


def render_sequence_scanner_html(pos_list, wt_list, hotspot_dict, scanned_count, is_scanning=False):
    total_aa = len(pos_list)
    row_size = 30
    rows_html = []
    detected_hotspots = []

    for start_i in range(0, total_aa, row_size):
        end_i = min(total_aa, start_i + row_size)
        start_pos = pos_list[start_i]
        cells = [f'<span class="seq-pos-label">{start_pos:03d}</span>']

        for idx in range(start_i, end_i):
            pos = pos_list[idx]
            aa = wt_list[idx]
            if idx < scanned_count:
                if pos in hotspot_dict:
                    h_info = hotspot_dict[pos]
                    detected_hotspots.append((pos, h_info["mutant"], h_info["score"], h_info["ko_items"]))
                    overlay_txt = " | ".join(h_info["ko_items"])
                    cells.append(
                        f'<span class="aa-cell aa-hotspot" data-pos="{pos}" data-overlay-title="{pos}번 위치 고위험 변이" data-overlay-body="{overlay_txt}"><span class="red-dot"></span>{aa}</span>'
                    )
                else:
                    aa_ko = AA_KO_NAMES.get(aa, aa)
                    cells.append(f'<span class="aa-cell" title="위치 {pos}번: {aa_ko}">{aa}</span>')
            elif is_scanning and idx == scanned_count:
                cells.append(f'<span class="aa-cell aa-cursor">{aa}</span>')
            else:
                cells.append(f'<span class="aa-cell aa-unscanned">{aa}</span>')

        for _ in range(row_size - (end_i - start_i)):
            cells.append('<span class="aa-cell"></span>')

        rows_html.append(f'<div class="seq-row">{"".join(cells)}</div>')

    if detected_hotspots:
        pill_items = [
            f'<span class="hotspot-pill" data-pos="{pos}" data-overlay-title="{mut} ({pos}번 위치)" data-overlay-body="{" | ".join(ko_items)}"><span class="hotspot-pill-dot"></span>{mut} ({sc:+.2f})</span>'
            for pos, mut, sc, ko_items in detected_hotspots
        ]
        pills_html = f'<div class="hotspot-pills-wrap"><span style="font-size:0.72rem; font-weight:700; color:#4A5568;">탐지된 고위험 변이 ({len(detected_hotspots)}/{len(hotspot_dict)}곳):</span>{"".join(pill_items)}</div>'
    else:
        pills_html = '<div class="hotspot-pills-wrap"><span style="font-size:0.74rem; color:#A0AEC0;">바이러스 아미노산 서열에서 고위험 변이 위치를 스캔 중입니다...</span></div>'

    status_badge = (
        f'<span style="background:#FFF5F5; color:#C53030; border:1px solid #FEB2B2; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;">스캔 중: {scanned_count}/{total_aa} aa</span>'
        if is_scanning
        else f'<span style="background:#EDF2F7; color:#1A202C; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;">스캔 완료: {total_aa} aa (고위험 {len(hotspot_dict)}곳)</span>'
    )

    return (
        '<div class="seq-scanner-card">'
        '<div class="seq-scanner-header">'
        f'<div class="seq-scanner-title">바이러스 아미노산 서열 맵 {status_badge}</div>'
        '<div class="seq-legend">'
        '<span><span style="display:inline-block;width:7px;height:7px;background:#E53E3E;border-radius:50%;margin-right:4px;box-shadow:0 0 4px #E53E3E;"></span>고위험 변이 위치 (마우스 오버)</span>'
        '</div></div>'
        f'<div class="seq-grid-box">{"".join(rows_html)}</div>'
        f'{pills_html}'
        '</div>'
    )


def render_top15_interactive_chart_html(top_15_df):
    scores = top_15_df["Score"].values
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    span = max(1e-5, s_max - s_min)

    rows_html = []
    for _, row in top_15_df.iterrows():
        pos = int(row["Position"])
        mname = str(row["Mutant_Name"])
        wt_c = str(row["WildType"])
        mut_c = str(row["Mutation"])
        sc = float(row["Score"])
        is_int = bool(row["Interface_Contact"])
        c_prob = float(row["Max_Contact_Prob"])

        width_pct = 18.0 + ((sc - s_min) / span) * 80.0
        bar_cls = "interface-bar" if is_int else "non-interface-bar"
        loc_txt = "결합 계면 (Interface)" if is_int else "비계면 (Non-Interface)"
        ko_change = format_aa_change_ko(wt_c, mut_c)
        overlay_title = f"{mname} ({pos}번 위치) · {loc_txt}"
        overlay_body = f"{ko_change}"

        row_str = (
            f'<div class="top15-bar-row" data-pos="{pos}" data-mutant="{mname}" data-overlay-title="{overlay_title}" data-overlay-body="{overlay_body}">'
            f'<div class="top15-label">{mname}</div>'
            f'<div class="top15-track"><div class="top15-fill {bar_cls}" style="width: {width_pct:.1f}%;"></div></div>'
            f'<div class="top15-score-val">{sc:+.4f}</div>'
            f'</div>'
        )
        rows_html.append(row_str)

    return (
        '<div class="top15-chart-card">'
        '<div class="top15-legend">'
        '<span class="top15-legend-item"><span class="top15-swatch" style="background:#1A202C;"></span>결합 계면 (Interface)</span>'
        '<span class="top15-legend-item"><span class="top15-swatch" style="background:#A0AEC0;"></span>비계면 (Non-Interface)</span>'
        '<span class="top15-legend-item"><span class="top15-swatch" style="background:#E53E3E;"></span>선택된 변이 위치</span>'
        '</div>'
        + "".join(rows_html)
        + '<div style="text-align:center; font-size:0.75rem; color:#718096; margin-top:8px; font-weight:600;">'
        '변이 적합도 로그 우도비 (Log-Likelihood Ratio — 높을수록 변이 출현 위험도 높음)'
        '</div></div>'
    )


def inject_hover_linking_script():
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;

            let overlay = doc.getElementById('aa-floating-overlay');
            if (!overlay) {
                overlay = doc.createElement('div');
                overlay.id = 'aa-floating-overlay';
                overlay.style.cssText = [
                    'position: fixed',
                    'z-index: 999999',
                    'pointer-events: none',
                    'display: none',
                    'background: rgba(255, 255, 255, 0.92)',
                    'color: #1A202C',
                    'padding: 6px 14px',
                    'border-radius: 999px',
                    'box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12)',
                    'border: none',
                    'font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Pretendard", sans-serif',
                    'max-width: 480px',
                    'backdrop-filter: blur(8px)'
                ].join(';');
                doc.body.appendChild(overlay);
            }

            if (doc._hotspotHoverBound) return;
            doc._hotspotHoverBound = true;

            function clearHighlights() {
                doc.querySelectorAll('.top15-bar-row.bar-hovered-red').forEach(el => el.classList.remove('bar-hovered-red'));
                doc.querySelectorAll('.aa-hotspot.seq-hovered-red, .hotspot-pill.seq-hovered-red').forEach(el => el.classList.remove('seq-hovered-red'));
                if (overlay) overlay.style.display = 'none';
            }

            function highlightByPos(pos) {
                doc.querySelectorAll('.top15-bar-row.bar-hovered-red').forEach(el => el.classList.remove('bar-hovered-red'));
                doc.querySelectorAll('.aa-hotspot.seq-hovered-red, .hotspot-pill.seq-hovered-red').forEach(el => el.classList.remove('seq-hovered-red'));
                if (!pos) return;
                doc.querySelectorAll('.top15-bar-row[data-pos="' + pos + '"]').forEach(el => {
                    el.classList.add('bar-hovered-red');
                });
                doc.querySelectorAll('.aa-hotspot[data-pos="' + pos + '"], .hotspot-pill[data-pos="' + pos + '"]').forEach(el => {
                    el.classList.add('seq-hovered-red');
                });
            }

            function showOverlayOnSequenceMap(trigger) {
                const pos = trigger.getAttribute('data-pos');
                const seqHotspot = pos ? doc.querySelector('.seq-grid-box .aa-hotspot[data-pos="' + pos + '"]') : null;
                const anchorEl = seqHotspot || trigger;
                const title = anchorEl.getAttribute('data-overlay-title') || trigger.getAttribute('data-overlay-title') || '';
                const body = anchorEl.getAttribute('data-overlay-body') || trigger.getAttribute('data-overlay-body') || '';
                if (!title && !body) return;

                const lines = body.split(' | ').map(item =>
                    '<div style="font-size:0.82rem; font-weight:700; color:#C53030; margin-top:1px;">' + item + '</div>'
                ).join('');
                overlay.innerHTML =
                    '<div style="font-size:0.70rem; color:#718096; font-weight:600; margin-bottom:1px;">' + title + '</div>' +
                    lines;
                overlay.style.display = 'block';

                const rect = anchorEl.getBoundingClientRect();
                const seqBox = doc.querySelector('.seq-grid-box');
                const boxRect = seqBox ? seqBox.getBoundingClientRect() : rect;
                const ow = overlay.offsetWidth;
                const oh = overlay.offsetHeight;

                let left = rect.right + 10;
                if (left + ow > boxRect.right - 6) {
                    left = Math.max(boxRect.left + 6, rect.left - ow - 10);
                }
                let top = rect.top - oh - 6;
                if (top < boxRect.top + 4) {
                    top = rect.bottom + 8;
                }
                overlay.style.left = left + 'px';
                overlay.style.top = top + 'px';
            }

            doc.addEventListener('mouseover', function(e) {
                const trigger = e.target.closest('.aa-hotspot[data-pos], .hotspot-pill[data-pos], .top15-bar-row[data-pos]');
                if (trigger) {
                    const pos = trigger.getAttribute('data-pos');
                    highlightByPos(pos);
                    showOverlayOnSequenceMap(trigger);
                }
            });

            doc.addEventListener('mouseout', function(e) {
                const trigger = e.target.closest('.aa-hotspot[data-pos], .hotspot-pill[data-pos], .top15-bar-row[data-pos]');
                if (trigger) {
                    const related = e.relatedTarget ? e.relatedTarget.closest('.aa-hotspot[data-pos], .hotspot-pill[data-pos], .top15-bar-row[data-pos]') : null;
                    if (!related) {
                        clearHighlights();
                    }
                }
            });
        })();
        </script>
        """,
        height=0,
    )


# --- Single-Block Full-Width Compact Title Header (Balanced Spacing) ---
LOGO_PATH = os.path.join(BASE_DIR, "iifa_logo.png")
_logo_img_html = ""
if os.path.exists(LOGO_PATH):
    with open(LOGO_PATH, "rb") as _lf:
        _logo_b64 = base64.b64encode(_lf.read()).decode("utf-8")
    _logo_img_html = f'<img src="data:image/png;base64,{_logo_b64}" style="height:46px; width:auto; display:block; margin:0;" alt="IIFA Logo">'

st.markdown(
    f'<div class="top-header-bar">'
    f'<div class="top-header-main">'
    f'{_logo_img_html}'
    f'<span class="main-title">위험 바이러스 변이 예측 모델</span>'
    f'</div>'
    f'<div class="sub-title">바이러스가 인체 세포에 결합하는 부위를 AI로 분석하여, 실제로 출현할 위험이 높은 돌연변이를 사전 예측하는 시스템</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# --- Presets (Use permanent non-iCloud local SSD cache so macOS never evicts files) ---
LOCAL_CACHE_RESULT_DIR = os.path.join(BASE_DIR, "data", "result")
RESULT_ROOT = LOCAL_CACHE_RESULT_DIR if os.path.exists(LOCAL_CACHE_RESULT_DIR) else os.path.join(BASE_DIR, "result")

PRESETS = {
    "니파 바이러스 G - 인간 Ephrin-B2 (2VSM 복합체 MSA)": {
        "local_msa": os.path.join(RESULT_ROOT, "NIPAH_G_EFNB2", "msa.a3m"),
        "receptor": "인간 Ephrin-B2 수용체 (EFNB2)",
        "organism": "니파 바이러스 (Nipah virus, PDB: 2VSM)",
        "description": "니파 바이러스 표면 당단백질 G와 인간 수용체 Ephrin-B2 복합체 MSA (숙주 137 aa + 바이러스 413 aa = 550 aa).",
    },
    "니파 바이러스 G (단일 바이러스 MSA)": {
        "local_msa": os.path.join(RESULT_ROOT, "NIPAH_G_EFNB2", "nipah_single.a3m"),
        "receptor": "인간 Ephrin-B2 수용체 (EFNB2)",
        "organism": "니파 바이러스 (Nipah virus)",
        "description": "니파 바이러스 당단백질 G 단일 사슬 MSA (532 aa).",
    },
    "사용자 지정 MSA 파일 업로드 (.a3m)": {
        "local_msa": None,
        "receptor": "사용자 지정",
        "organism": "사용자 입력 MSA",
        "description": "로컬 Mac의 .a3m 파일을 mooo4090 서버로 전송하여 실시간 추론을 수행합니다.",
    },
    "단일 아미노산 서열 직접 입력 (ColabFold API + Pairformer)": {
        "local_msa": None,
        "receptor": "사용자 지정",
        "organism": "사용자 입력 서열",
        "description": "단일 서열을 mooo4090 서버로 전송하여 ColabFold MSA 검색 및 변이 확률 추론을 수행합니다.",
    },
}

# --- Session State ---
DEFAULT_LIVE_KEY = "니파 바이러스 G - 인간 Ephrin-B2 (2VSM 복합체 MSA)"
if "live_analyzed" not in st.session_state:
    st.session_state["live_analyzed"] = False
if "live_target_name" not in st.session_state or st.session_state["live_target_name"] not in PRESETS:
    st.session_state["live_target_name"] = DEFAULT_LIVE_KEY
if "last_logs" not in st.session_state:
    st.session_state["last_logs"] = []
if "animate_live_scan" not in st.session_state:
    st.session_state["animate_live_scan"] = False

left_col, mid_col, right_col = st.columns([2.8, 3.6, 3.6], gap="medium")

# ==========================================
# [Column 1: Left 1/3] 1. MSA 입력
# ==========================================
with left_col:
    st.markdown('<div class="sub-header">1. MSA 입력</div>', unsafe_allow_html=True)

    selected_mode = st.selectbox("분석 대상 바이러스-수용체 복합체 선택", list(PRESETS.keys()), index=0)
    preset_info = PRESETS[selected_mode]

    st.markdown(
        f"""
        <div style="background: rgba(0, 0, 0, 0.02); padding: 11px 13px; border-radius: 9px; border-left: 4px solid #1A202C; margin-bottom: 10px; font-size: 0.85rem;">
            <strong>바이러스 종:</strong> {preset_info['organism']}<br>
            <strong>숙주 수용체:</strong> {preset_info['receptor']}<br>
            <span style="font-size: 0.80rem; color: #718096;">{preset_info['description']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_msa_path = None
    input_sequence = None

    if selected_mode in [
        "니파 바이러스 G - 인간 Ephrin-B2 (2VSM 복합체 MSA)",
        "니파 바이러스 G (단일 바이러스 MSA)",
    ]:
        input_msa_path = st.text_input("입력 MSA 파일 경로 (.a3m)", value=preset_info["local_msa"])
        if input_msa_path and os.path.exists(input_msa_path):
            import html as _html
            with open(input_msa_path, "r") as f:
                escaped_msa = _html.escape(f.read(4000))
            st.markdown(
                f'<div style="font-size:0.78rem; font-weight:700; color:#4A5568; margin-bottom:3px;">입력 MSA 서열 미리보기 (.a3m)</div>'
                f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.74rem; line-height:1.45; '
                f'background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:7px 10px; '
                f'height:54px; overflow-y:auto; overflow-x:auto; white-space:pre; color:#2D3748; margin-bottom:10px;">'
                f'{escaped_msa}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.error(f"MSA 파일을 찾을 수 없습니다: {input_msa_path}")

    elif selected_mode == "사용자 지정 MSA 파일 업로드 (.a3m)":
        uploaded_file = st.file_uploader("MSA 파일 업로드 (.a3m)", type=["a3m", "fasta", "txt"])
        if uploaded_file is not None:
            saved_upload_path = os.path.join(LOCAL_IO_DIR, "uploaded_input.a3m")
            with open(saved_upload_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            input_msa_path = saved_upload_path
            st.success("업로드된 MSA 파일이 저장되었습니다.")
        else:
            default_custom_msa = os.path.join(BASE_DIR, "result", "NIPAH_G_EFNB2", "msa.a3m")
            input_msa_path = st.text_input("또는 로컬 .a3m 경로 직접 입력", value=default_custom_msa)

    else:
        default_seq = "QNYTRSTDNQAVIKDALQGIQQQIKGLADKIGTEIGPKVSLIDTSSTITIPANIGLLGSKISQSTASINENVNEKCKFTLPPLKIHECNISCPNPLPFREYRPQTEGVSNLVGLPNNICLQKTSNQILKPKLISYTLPVVGQSGTCITDPLLAMDEGYFAYSHLERIGSCSRGVSKQRIIGVGEVLDRGDEVPSLFMTNVWTPPNPNTVYHCSAVYNNEFYYVLCAVSTVGDPILNSTYWSGSLMMTRLAVKPKSNGGGYNQHQLALRSIEKGRYDKVMPYGPSGIKQGDTLYFPAVGFLVRTEFKYNDSNCPITKCQYSKPENCRLSMGIRPNSHYILRSGLLKYNLSDGENPKVVFIEISDQRLSIGSPSKIYDSLGQPVFYQASFSWDTMIKFGDVLTVNPLVVNWRNNTVISRPGQSQCPRFNTCPEICWEGVYNDAFLIDRINWISAGVFLDSNQTAENPVFTVFKDNEILYRAQLASEDTNAQKTITNCFLLKNKIWCISLVEIYDTGDNVIRPKLFAVKIPEQCT"
        input_sequence = st.text_area("아미노산 서열 입력", value=default_seq, height=110)

    max_positions = 10
    max_seqs = 64
    use_lora = False

    btn_col_run, btn_col_reset = st.columns([4.2, 1.1], gap="small")
    with btn_col_run:
        start_live_clicked = st.button("변이 위험도 실시간 예측 시작 (mooo4090)", use_container_width=True)
    with btn_col_reset:
        reset_live_clicked = st.button("↻", help="화면 초기화 (새로고침)", use_container_width=True)

    if reset_live_clicked:
        st.session_state["live_analyzed"] = False
        st.session_state["animate_live_scan"] = False
        st.rerun()

    if start_live_clicked:
        progress_bar = st.progress(0, text="입력 데이터 준비 중...")
        status_box = st.empty()
        logs = []

        try:
            status_box.info("[1/4단계] mooo4090 원격 작업 공간 준비 중...")
            subprocess.run(
                ["ssh", REMOTE_HOST_SCP, f"mkdir -p {REMOTE_RUN_DIR} && chmod -R 777 {REMOTE_RUN_DIR}"],
                check=True,
                capture_output=True,
                text=True,
            )

            remote_cmd = [
                "ssh",
                REMOTE_HOST_EXEC,
                REMOTE_PYTHON,
                "-u",
                REMOTE_SCRIPT,
                "--output_dir",
                REMOTE_RUN_DIR,
                "--max_positions",
                str(max_positions),
                "--max_seqs",
                str(max_seqs),
            ]
            if use_lora:
                remote_cmd.append("--use_lora")

            if input_msa_path:
                if not os.path.exists(input_msa_path):
                    st.error(f"MSA 파일을 찾을 수 없습니다: {input_msa_path}")
                    st.stop()
                remote_input_msa = f"{REMOTE_RUN_DIR}/input_from_mac.a3m"
                status_box.info("[2/4단계] Mac -> mooo4090 서버로 MSA 파일 전송 중...")
                progress_bar.progress(5, text="MSA 파일 전송 중...")
                subprocess.run(
                    ["scp", input_msa_path, f"{REMOTE_HOST_SCP}:{remote_input_msa}"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                remote_cmd.extend(["--msa_path", remote_input_msa])
            elif input_sequence:
                clean_seq = input_sequence.strip().replace("\n", "").replace(" ", "")
                remote_cmd.extend(["--sequence", clean_seq])
            else:
                st.error("유효한 MSA 파일 또는 서열을 입력해 주세요.")
                st.stop()

            status_box.info("[3/4단계] mooo4090 (RTX 4090)에서 MSA-Pairformer 추론 실행 중...")
            process = subprocess.Popen(
                remote_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    logs.append(line)
                    clean_line = line.strip()
                    if clean_line.startswith("PROGRESS:"):
                        try:
                            pct = int(clean_line.split(":")[1])
                            progress_bar.progress(min(95, pct), text=f"mooo4090 GPU 추론 중... {pct}%")
                        except ValueError:
                            pass
                    elif clean_line.startswith("LOG:"):
                        msg = clean_line.replace("LOG:", "").strip()
                        status_box.info(f"[mooo4090] {msg}")

            if process.returncode != 0:
                st.error("mooo4090 원격 추론 실패!")
                st.code("".join(logs), language="bash")
                st.stop()

            progress_bar.progress(97, text="추론 결과 다운로드 중 (mooo4090 -> Mac)...")
            status_box.info("[4/4단계] scores.csv 및 contact_map.npy 다운로드 중...")
            local_scores_path = os.path.join(LOCAL_IO_DIR, "scores.csv")
            local_cmap_path = os.path.join(LOCAL_IO_DIR, "contact_map.npy")

            subprocess.run(
                ["scp", f"{REMOTE_HOST_SCP}:{REMOTE_RUN_DIR}/scores.csv", local_scores_path],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["scp", f"{REMOTE_HOST_SCP}:{REMOTE_RUN_DIR}/contact_map.npy", local_cmap_path],
                check=True,
                capture_output=True,
                text=True,
            )

            progress_bar.progress(100, text="완료! 결과 동기화 성공")
            status_box.success("mooo4090 추론 및 로컬 다운로드 완료!")
            st.session_state["live_analyzed"] = True
            st.session_state["live_target_name"] = selected_mode
            st.session_state["last_logs"] = logs
            st.session_state["animate_live_scan"] = True
            time.sleep(0.2)
            st.rerun()

        except Exception as e:
            st.error(f"실행 오류: {e}")
            if logs:
                st.code("".join(logs), language="bash")

# ==========================================
# [Column 2 & Column 3] 2. 바이러스 서열 단일 변이 위치 예측 & 3. 변이 확률
# ==========================================
local_scores_path = os.path.join(LOCAL_IO_DIR, "scores.csv")
local_cmap_path = os.path.join(LOCAL_IO_DIR, "contact_map.npy")

if st.session_state["live_analyzed"] and os.path.exists(local_scores_path) and os.path.exists(local_cmap_path):
    df = pd.read_csv(local_scores_path)
    contact_map = np.load(local_cmap_path)
    seq_len = contact_map.shape[0]

    is_contact_list = []
    max_probs = []
    for _, row in df.iterrows():
        pos = int(row["Position"])
        map_idx = pos - 1
        if 0 <= map_idx < contact_map.shape[0]:
            contacts = contact_map[map_idx]
            diag_mask = np.abs(np.arange(len(contacts)) - map_idx) > 8
            valid_contacts = contacts[diag_mask]
            max_val = float(np.max(valid_contacts)) if len(valid_contacts) > 0 else 0.0
        else:
            max_val = 0.0
        max_probs.append(max_val)
        is_contact_list.append(max_val > 0.12)

    df["Max_Contact_Prob"] = max_probs
    df["Interface_Contact"] = is_contact_list
    df_muts = df[df["WildType"] != df["Mutation"]].copy()
    df_sorted = df_muts.sort_values(by="Score", ascending=False)

    pos_wt_series = df.groupby("Position")["WildType"].first().sort_index()
    pos_list = [int(p) for p in pos_wt_series.index.tolist()]
    wt_list = [str(w) for w in pos_wt_series.values.tolist()]

    top_15 = df_sorted.head(15).copy()
    hotspot_dict = {}
    for _, r in top_15.iterrows():
        p = int(r["Position"])
        mname = str(r["Mutant_Name"])
        wt_c = str(r["WildType"])
        mut_c = str(r["Mutation"])
        sc = float(r["Score"])
        ko_change = format_aa_change_ko(wt_c, mut_c)
        item_desc = f"{mname}: {ko_change}"
        if p not in hotspot_dict:
            hotspot_dict[p] = {
                "mutant": mname,
                "mutants_all": [mname],
                "ko_change": ko_change,
                "ko_items": [item_desc],
                "score": sc,
                "interface": bool(r["Interface_Contact"]),
            }
        else:
            hotspot_dict[p]["mutants_all"].append(mname)
            hotspot_dict[p]["ko_items"].append(item_desc)

    total_muts = len(df_muts)
    max_score = df_muts["Score"].max()

    with mid_col:
        st.markdown('<div class="sub-header">2. 바이러스 서열 단일 변이 위치 예측</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="metric-container">
                <div class="metric-card">
                    <div class="metric-value">{len(pos_list)} aa</div>
                    <div class="metric-label">서열 길이</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{total_muts:,}</div>
                    <div class="metric-label">평가 변이 수</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{max_score:+.2f}</div>
                    <div class="metric-label">최대 위험도</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value" style="color: #E53E3E;">{len(hotspot_dict)}곳</div>
                    <div class="metric-label">고위험 위치</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        scanner_placeholder = st.empty()
        if st.session_state.get("animate_live_scan", False):
            total_aa = len(pos_list)
            for s in range(1, 16):
                scanned_now = int(total_aa * (s / 15))
                scanner_placeholder.markdown(
                    render_sequence_scanner_html(
                        pos_list,
                        wt_list,
                        hotspot_dict,
                        scanned_count=scanned_now,
                        is_scanning=(s < 15),
                    ),
                    unsafe_allow_html=True,
                )
                time.sleep(0.25)
            st.session_state["animate_live_scan"] = False
        else:
            scanner_placeholder.markdown(
                render_sequence_scanner_html(
                    pos_list,
                    wt_list,
                    hotspot_dict,
                    scanned_count=len(pos_list),
                    is_scanning=False,
                ),
                unsafe_allow_html=True,
            )

    with right_col:
        st.markdown('<div class="sub-header">3. 변이 확률</div>', unsafe_allow_html=True)
        tab1, tab2, tab3 = st.tabs(["상위 15개 고위험 변이", "2D 구조 접촉 지도", "전체 변이 데이터 표"])

        with tab1:
            st.markdown(
                render_top15_interactive_chart_html(top_15),
                unsafe_allow_html=True,
            )

        with tab2:
            fig, ax = plt.subplots(figsize=(5.5, 4.6))
            fig.patch.set_alpha(0)
            ax.patch.set_alpha(0)
            im = ax.imshow(contact_map, cmap="gray_r", interpolation="nearest", vmin=0, vmax=1)
            ax.set_title(f"2D Residue Contact Probability Map ({seq_len}x{seq_len})", color="black", fontsize=10, pad=10)
            ax.set_xlabel("Residue Index", fontsize=9)
            ax.set_ylabel("Residue Index", fontsize=9)
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Contact Prob", color="black", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)

        with tab3:
            df_table = df_sorted.copy()
            df_table["Interface_Location"] = df_table["Interface_Contact"].map(
                {True: "결합 계면 (Yes)", False: "비계면 (No)"}
            )
            st.dataframe(
                df_table,
                column_order=["Position", "WildType", "Mutation", "Score", "Interface_Location", "Max_Contact_Prob"],
                column_config={
                    "Score": st.column_config.ProgressColumn(
                        "변이 확률 (LLR)",
                        format="%.3f",
                        min_value=float(df_muts["Score"].min()),
                        max_value=float(df_muts["Score"].max()),
                    ),
                    "Position": st.column_config.NumberColumn("위치", format="%d"),
                    "WildType": st.column_config.TextColumn("원래 AA"),
                    "Mutation": st.column_config.TextColumn("변이 AA"),
                    "Interface_Location": st.column_config.TextColumn("결합 계면"),
                    "Max_Contact_Prob": st.column_config.ProgressColumn(
                        "접촉 확률",
                        format="%.2f",
                        min_value=0.0,
                        max_value=1.0,
                    ),
                },
                use_container_width=True,
                hide_index=True,
                height=440,
            )

    inject_hover_linking_script()
