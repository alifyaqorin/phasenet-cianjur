# -*- coding: utf-8 -*-
"""
PhaseNet Cianjur - ENZ paper style FINAL

Versi final ini dibuat untuk kebutuhan laporan:
- Tetap memakai PhaseNet via SeisBench
- Plot 3 komponen: E, N, Z
- Plot probability P dan S
- Layout melebar ke samping, mirip paper
- Nama stasiun di sisi kiri
- Waktu sumbu-x ditampilkan sebagai Time (s)
- Skala waktu dibuat 0–120 s
- Ada padding kiri kecil supaya garis P tetap terlihat jelas
- Detail numerik (P_time, S_time, S-P, P_prob, S_prob, method) disimpan di CSV

Catatan penting:
- Waktu pada plot ini adalah waktu tampilan yang di-reset dari awal jendela plot,
  BUKAN waktu absolut.
- Pick P dan S tetap dihitung dari hasil inferensi PhaseNet, tidak berubah.

Output:
- Output/phasenet_cianjur_paper_enz_final/phasenet_picks_summary_final.csv
- Output/phasenet_cianjur_paper_enz_final/phasenet_valid_pairs_only_final.csv
- Output/phasenet_cianjur_paper_enz_final/plots/<station>_paper_enz_final.png
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from obspy import read, Stream
import seisbench.models as sbm

# =========================================================
# KONFIGURASI
# =========================================================
BASE_DIR = Path(r"C:\Pelatihan Data Gempa\PhaseNet")
INPUT_DIR = BASE_DIR / "Input" / "cianjur_event_3comp"
OUTPUT_DIR = BASE_DIR / "Output" / "phasenet_cianjur_paper_enz_final"

# area pencarian arrival dalam file event
P_SEARCH_START_SEC = 55.0
P_SEARCH_END_SEC = 180.0

P_THRESHOLD = 0.25
S_THRESHOLD = 0.20
FALLBACK_P_THRESHOLD = 0.06
FALLBACK_S_THRESHOLD = 0.03

MIN_SP_SEC = 0.20
MAX_SP_SEC = 50.0

FORCE_P_IN_WINDOW = True
FORCE_S_AFTER_P = True

USE_DENOISER = True
DEVICE = "cpu"

DISPLAY_FILTER = True
DISPLAY_FREQMIN = 1.0
DISPLAY_FREQMAX = 15.0

# ---------------------------------------------------------
# PARAMETER TAMPILAN PLOT FINAL
# ---------------------------------------------------------
# Plot ditampilkan dari awal jendela tampilan = 0 s sampai 120 s
DISPLAY_WINDOW_SEC = 120.0

# padding kiri visual supaya garis P tidak nempel di frame kiri
LEFT_PAD_SEC = 2.0

WF_COLOR = "black"
P_COLOR = "#2ca7a0"
S_COLOR = "#a24c8e"
GRID_ALPHA = 0.08
BACKGROUND = "white"
DPI = 250


def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def prepare_inference_stream(st: Stream) -> Stream:
    st = st.copy()
    st.sort()
    st.merge(method=1, fill_value=0)

    for tr in st:
        tr.detrend("demean")
        tr.detrend("linear")
        tr.taper(max_percentage=0.02, type="cosine")

        if abs(float(tr.stats.sampling_rate) - 100.0) > 1e-6:
            tr.resample(100.0)

        data = tr.data.astype(np.float32)
        std = np.std(data)
        if std == 0 or np.isnan(std):
            std = 1.0
        tr.data = ((data - np.mean(data)) / std).astype(np.float32)

    return st


def prepare_display_stream(st: Stream) -> Stream:
    st = st.copy()
    st.sort()
    st.merge(method=1, fill_value=0)

    for tr in st:
        tr.detrend("demean")
        tr.detrend("linear")
        tr.taper(max_percentage=0.02, type="cosine")

        if abs(float(tr.stats.sampling_rate) - 100.0) > 1e-6:
            tr.resample(100.0)

        if DISPLAY_FILTER:
            try:
                tr.filter(
                    "bandpass",
                    freqmin=DISPLAY_FREQMIN,
                    freqmax=DISPLAY_FREQMAX,
                    corners=4,
                    zerophase=True,
                )
            except Exception:
                pass

        tr.data = tr.data.astype(np.float32)

    return st


def trace_by_component(st: Stream):
    out = {"Z": None, "N": None, "E": None}
    for tr in st:
        ch = getattr(tr.stats, "channel", "").upper()
        if ch.endswith("Z"):
            out["Z"] = tr
        elif ch.endswith("N"):
            out["N"] = tr
        elif ch.endswith("E"):
            out["E"] = tr
    return out


def _extract_phase_label_from_string(text: str):
    if text is None:
        return None
    u = str(text).upper().strip()
    tokens = [t for t in re.split(r"[^A-Z0-9]+", u) if t]
    for tok in reversed(tokens):
        if tok in {"P", "S", "N"}:
            return tok
    if u.endswith(("_P", ".P", "-P", " P")):
        return "P"
    if u.endswith(("_S", ".S", "-S", " S")):
        return "S"
    if u.endswith(("_N", ".N", "-N", " N")):
        return "N"
    if len(u) > 0 and u[-1] in {"P", "S", "N"}:
        return u[-1]
    return None


def extract_prob_traces(pred_stream: Stream):
    p_tr = s_tr = n_tr = None
    for tr in pred_stream:
        candidates = [
            getattr(tr.stats, "channel", ""),
            getattr(tr.stats, "location", ""),
            getattr(tr, "id", ""),
        ]
        phase = None
        for c in candidates:
            phase = _extract_phase_label_from_string(c)
            if phase is not None:
                break
        if phase == "P" and p_tr is None:
            p_tr = tr
        elif phase == "S" and s_tr is None:
            s_tr = tr
        elif phase == "N" and n_tr is None:
            n_tr = tr
    return p_tr, s_tr, n_tr


def find_peak_candidates(tr, threshold=0.30):
    if tr is None or len(tr.data) == 0:
        return []
    data = np.asarray(tr.data, dtype=float)
    peaks = []
    for i in range(1, len(data) - 1):
        if data[i] >= threshold and data[i] >= data[i - 1] and data[i] >= data[i + 1]:
            peaks.append((i, float(data[i])))
    return peaks


def find_all_local_peaks(tr):
    if tr is None or len(tr.data) == 0:
        return []
    data = np.asarray(tr.data, dtype=float)
    peaks = []
    for i in range(1, len(data) - 1):
        if data[i] >= data[i - 1] and data[i] >= data[i + 1]:
            peaks.append((i, float(data[i])))
    return peaks


def filter_candidates_by_time(tr, candidates, tmin=None, tmax=None):
    if tr is None:
        return []
    sr = float(tr.stats.sampling_rate)
    out = []
    for idx, prob in candidates:
        t_rel = idx / sr
        if tmin is not None and t_rel < tmin:
            continue
        if tmax is not None and t_rel > tmax:
            continue
        out.append((idx, prob, t_rel))
    return out


def window_stat(data, i0, i1):
    i0 = max(0, int(i0))
    i1 = min(len(data), int(i1))
    if i1 <= i0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data[i0:i1]))))


def onset_ratio(tr, idx, before_s=0.6, after_s=0.8):
    if tr is None:
        return 1.0
    sr = float(tr.stats.sampling_rate)
    data = np.asarray(tr.data, dtype=float)

    ib0 = idx - int(before_s * sr)
    ib1 = idx
    ia0 = idx
    ia1 = idx + int(after_s * sr)

    r_before = window_stat(data, ib0, ib1)
    r_after = window_stat(data, ia0, ia1)

    if r_before <= 1e-8:
        r_before = 1e-8
    return r_after / r_before


def horizontal_energy_score(st_proc: Stream, idx, before_s=0.8, after_s=1.2):
    comp = trace_by_component(st_proc)
    vals = []
    for key in ["N", "E"]:
        tr = comp.get(key)
        if tr is None:
            continue
        vals.append(onset_ratio(tr, idx, before_s=before_s, after_s=after_s))
    if vals:
        return float(np.mean(vals))
    ztr = comp.get("Z") or comp.get("N") or comp.get("E")
    return onset_ratio(ztr, idx, before_s=before_s, after_s=after_s)


def vertical_energy_score(st_proc: Stream, idx, before_s=0.5, after_s=0.7):
    comp = trace_by_component(st_proc)
    ztr = comp.get("Z") or comp.get("N") or comp.get("E")
    return onset_ratio(ztr, idx, before_s=before_s, after_s=after_s)


def choose_best_p_candidate(st_proc: Stream, p_tr, strict_threshold=0.30):
    strict_peaks = filter_candidates_by_time(
        p_tr,
        find_peak_candidates(p_tr, strict_threshold),
        tmin=P_SEARCH_START_SEC,
        tmax=P_SEARCH_END_SEC,
    )

    def score_fn(cand):
        idx, prob, t_rel = cand
        zscore = min(vertical_energy_score(st_proc, idx), 6.0)
        return (1.00 * prob) + (0.22 * zscore)

    if strict_peaks:
        best = sorted(strict_peaks, key=lambda c: (-score_fn(c), c[2]))[0]
        return best, "strict_threshold"

    if FORCE_P_IN_WINDOW:
        all_peaks = filter_candidates_by_time(
            p_tr,
            find_all_local_peaks(p_tr),
            tmin=P_SEARCH_START_SEC,
            tmax=P_SEARCH_END_SEC,
        )
        all_peaks = [c for c in all_peaks if c[1] >= FALLBACK_P_THRESHOLD]
        if all_peaks:
            best = sorted(all_peaks, key=lambda c: (-score_fn(c), c[2]))[0]
            return best, "forced_best_in_window"

    return None, "none"


def choose_best_s_candidate(st_proc: Stream, s_tr, p_rel_sec, strict_threshold=0.30):
    tmin = p_rel_sec + MIN_SP_SEC
    tmax = min(p_rel_sec + MAX_SP_SEC, 360.0)

    strict_peaks = filter_candidates_by_time(
        s_tr,
        find_peak_candidates(s_tr, strict_threshold),
        tmin=tmin,
        tmax=tmax,
    )

    def score_fn(cand):
        idx, prob, t_rel = cand
        hscore = min(horizontal_energy_score(st_proc, idx), 8.0)
        sep_bonus = min(max((t_rel - p_rel_sec) / 5.0, 0.0), 1.5)
        return (1.00 * prob) + (0.22 * hscore) + (0.03 * sep_bonus)

    if strict_peaks:
        best = sorted(strict_peaks, key=lambda c: (-score_fn(c), c[2]))[0]
        return best, "strict_threshold"

    fallback_peaks = filter_candidates_by_time(
        s_tr,
        find_peak_candidates(s_tr, FALLBACK_S_THRESHOLD),
        tmin=tmin,
        tmax=tmax,
    )
    if fallback_peaks:
        best = sorted(fallback_peaks, key=lambda c: (-score_fn(c), c[2]))[0]
        return best, "fallback_threshold"

    if FORCE_S_AFTER_P:
        all_peaks = filter_candidates_by_time(
            s_tr,
            find_all_local_peaks(s_tr),
            tmin=tmin,
            tmax=tmax,
        )
        if all_peaks:
            best = sorted(all_peaks, key=lambda c: (-score_fn(c), c[2]))[0]
            return best, "forced_best_after_P"

    return None, "none"


def select_p_then_s(st_proc: Stream, p_tr, s_tr):
    p_pick, p_method = choose_best_p_candidate(st_proc, p_tr, strict_threshold=P_THRESHOLD)

    p_time = None
    p_prob = np.nan
    p_rel_sec = np.nan
    if p_pick is not None:
        _, p_prob, p_rel_sec = p_pick
        p_time = p_tr.stats.starttime + p_rel_sec

    s_pick = None
    s_method = "none"
    s_time = None
    s_prob = np.nan
    s_rel_sec = np.nan

    if p_time is not None:
        s_pick, s_method = choose_best_s_candidate(
            st_proc, s_tr, p_rel_sec, strict_threshold=S_THRESHOLD
        )
        if s_pick is not None:
            _, s_prob, s_rel_sec = s_pick
            s_time = s_tr.stats.starttime + s_rel_sec

    pair_valid = (p_time is not None) and (s_time is not None)
    sp_val = float(s_time - p_time) if pair_valid else np.nan

    return {
        "P_pick": p_time is not None,
        "S_pick": s_time is not None,
        "P_time": p_time,
        "S_time": s_time,
        "P_rel_sec": p_rel_sec,
        "S_rel_sec": s_rel_sec,
        "S_minus_P_sec": sp_val,
        "P_prob": p_prob,
        "S_prob": s_prob,
        "P_method": p_method,
        "S_method": s_method,
        "pair_valid": pair_valid,
    }


def robust_scale_for_plot(y, q=95.0):
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y
    scale = np.percentile(np.abs(y), q)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = np.max(np.abs(y))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return y / scale


def format_time_or_empty(t):
    return str(t) if t is not None else ""


def plot_station_paper_enz(st_display: Stream, p_tr, s_tr, pick_info, out_png: Path, station: str):
    comp = trace_by_component(st_display)
    ref_tr = comp.get("E") or comp.get("N") or comp.get("Z")
    if ref_tr is None:
        return

    sr = float(ref_tr.stats.sampling_rate)

    # jendela tampilan dibuat dari sedikit sebelum P sampai +120 detik dari titik awal tampilan
    # sehingga setelah digeser, P tampak sekitar x = LEFT_PAD_SEC
    if pick_info.get("P_time") is None or np.isnan(pick_info.get("P_rel_sec", np.nan)):
        x0_abs = 0.0
        x1_abs = min((ref_tr.stats.npts - 1) / sr, DISPLAY_WINDOW_SEC)
        p_vis = None
        s_vis = None
    else:
        p_ref = float(pick_info["P_rel_sec"])
        x0_abs = max(0.0, p_ref - LEFT_PAD_SEC)
        x1_abs = min((ref_tr.stats.npts - 1) / sr, x0_abs + DISPLAY_WINDOW_SEC)
        p_vis = p_ref - x0_abs
        s_vis = float(pick_info["S_rel_sec"]) - x0_abs if pick_info["S_time"] is not None else None

    fig, axes = plt.subplots(
        4, 1,
        figsize=(10.8, 5.2),
        dpi=DPI,
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 0.9], "hspace": 0.16}
    )
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.95, bottom=0.12)

    comp_order = ["E", "N", "Z"]
    panel_tags = ["(i)", "(ii)", "(iii)"]

    for ax, cname, tag in zip(axes[:3], comp_order, panel_tags):
        tr = comp.get(cname)
        if tr is None:
            ax.text(
                0.5, 0.5, f"Komponen {cname} tidak ada",
                ha="center", va="center", transform=ax.transAxes, fontsize=8
            )
            ax.set_ylabel("Amplitude", fontsize=8)
            ax.grid(True, alpha=GRID_ALPHA, linewidth=0.45)
            continue

        t_abs = np.arange(tr.stats.npts) / tr.stats.sampling_rate
        mask = (t_abs >= x0_abs) & (t_abs <= x1_abs)
        t_plot = t_abs[mask] - x0_abs
        y_plot = np.asarray(tr.data[mask], dtype=float)
        y_plot = robust_scale_for_plot(y_plot, q=95.0)

        ax.plot(t_plot, y_plot, color=WF_COLOR, linewidth=1.35)

        if p_vis is not None:
            ax.axvline(p_vis, color=P_COLOR, linewidth=1.2, label="P" if cname == "E" else None)
        if s_vis is not None:
            ax.axvline(s_vis, color=S_COLOR, linewidth=1.2, label="S" if cname == "E" else None)

        ax.text(0.02, 0.86, tag, transform=ax.transAxes, fontsize=8, ha="left", va="center")
        ax.text(
            0.96, 0.86, cname, transform=ax.transAxes, fontsize=8, ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="0.5", alpha=0.95)
        )

        ax.set_ylabel("Amplitude", fontsize=8)
        ax.grid(True, alpha=GRID_ALPHA, linewidth=0.45)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axp = axes[3]
    if p_tr is not None:
        tp_abs = np.arange(p_tr.stats.npts) / p_tr.stats.sampling_rate
        mp = (tp_abs >= x0_abs) & (tp_abs <= x1_abs)
        axp.plot(
            tp_abs[mp] - x0_abs,
            np.asarray(p_tr.data[mp], dtype=float),
            color=P_COLOR, linewidth=1.2, linestyle="--", label="P Prediction"
        )

    if s_tr is not None:
        ts_abs = np.arange(s_tr.stats.npts) / s_tr.stats.sampling_rate
        ms = (ts_abs >= x0_abs) & (ts_abs <= x1_abs)
        axp.plot(
            ts_abs[ms] - x0_abs,
            np.asarray(s_tr.data[ms], dtype=float),
            color=S_COLOR, linewidth=1.2, linestyle="-.", label="S Prediction"
        )

    if p_vis is not None:
        axp.axvline(p_vis, color=P_COLOR, linewidth=1.0)
    if s_vis is not None:
        axp.axvline(s_vis, color=S_COLOR, linewidth=1.0)

    axp.text(0.02, 0.83, "(iv)", transform=axp.transAxes, fontsize=8, ha="left", va="center")
    axp.set_ylabel("Probability", fontsize=8)
    axp.set_xlabel("Time (s)", fontsize=9)
    axp.set_ylim(0, 1.05)
    axp.grid(True, alpha=GRID_ALPHA, linewidth=0.45)
    axp.tick_params(axis="both", labelsize=8)
    axp.spines["top"].set_visible(False)
    axp.spines["right"].set_visible(False)
    axp.legend(loc="upper right", fontsize=8, frameon=False)

    fig.text(0.06, 0.94, f"Station: {station}", ha="left", va="top", fontsize=10, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, loc="upper right", fontsize=8, frameon=False)

    for ax in axes:
        ax.set_xlim(-0.2, DISPLAY_WINDOW_SEC)
        ax.set_xticks([0, 20, 40, 60, 80, 100, 120])

    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_summary_prob(df: pd.DataFrame, out_png: Path):
    if df.empty:
        return
    x = np.arange(len(df))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(10, len(df) * 0.42), 4.8), dpi=220)
    ax.bar(x - width / 2, df["P_prob"].fillna(0), width=width, color="0.55", label="P probability")
    ax.bar(x + width / 2, df["S_prob"].fillna(0), width=width, color="0.82", edgecolor="black", label="S probability")
    ax.set_xticks(x)
    ax.set_xticklabels(df["station"], rotation=90)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Peak probability")
    ax.set_title("Peak PhaseNet probabilities by station")
    ax.grid(alpha=0.25, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_summary_sp(df: pd.DataFrame, out_png: Path):
    valid = df[df["pair_valid"] == True].copy()
    if valid.empty:
        return

    valid = valid.sort_values("S_minus_P_sec")
    x = np.arange(len(valid))

    fig, ax = plt.subplots(figsize=(max(10, len(valid) * 0.42), 4.8), dpi=220)
    ax.bar(x, valid["S_minus_P_sec"], color="0.65", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(valid["station"], rotation=90)
    ax.set_ylabel("S-P (s)")
    ax.set_title("S-P time by station (valid P-S pairs)")
    ax.grid(alpha=0.25, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    safe_mkdir(OUTPUT_DIR)
    safe_mkdir(OUTPUT_DIR / "plots")

    files = sorted(INPUT_DIR.glob("*.mseed"))
    if not files:
        raise FileNotFoundError(f"Tidak ada file .mseed di {INPUT_DIR}")

    print("[INFO] Loading PhaseNet...")
    phasenet = sbm.PhaseNet.from_pretrained("original")

    if USE_DENOISER:
        print("[INFO] Loading DeepDenoiser...")
        denoiser = sbm.DeepDenoiser.from_pretrained("original")
    else:
        denoiser = None

    try:
        phasenet.to(DEVICE)
        if denoiser is not None:
            denoiser.to(DEVICE)
    except Exception:
        pass

    rows = []

    for f in files:
        station = f.stem.replace("_event_3comp", "")
        print(f"[INFO] Processing {station}")

        st_raw = read(str(f))
        st_infer = prepare_inference_stream(st_raw)
        st_display = prepare_display_stream(st_raw)

        if denoiser is not None:
            try:
                st_tmp = denoiser.annotate(st_infer)
                if not isinstance(st_tmp, Stream):
                    st_tmp = st_infer.copy()
            except Exception:
                st_tmp = st_infer.copy()
        else:
            st_tmp = st_infer.copy()

        pred = phasenet.annotate(st_tmp)
        p_tr, s_tr, _ = extract_prob_traces(pred)

        if p_tr is None or s_tr is None:
            print(f"[WARN] Probability trace P/S tidak lengkap di {station}")

        pick_info = select_p_then_s(st_infer, p_tr, s_tr)

        rows.append({
            "station": station,
            "P_pick": pick_info["P_pick"],
            "S_pick": pick_info["S_pick"],
            "P_time": format_time_or_empty(pick_info["P_time"]),
            "S_time": format_time_or_empty(pick_info["S_time"]),
            "P_rel_sec": pick_info["P_rel_sec"],
            "S_rel_sec": pick_info["S_rel_sec"],
            "S_minus_P_sec": pick_info["S_minus_P_sec"],
            "P_prob": pick_info["P_prob"],
            "S_prob": pick_info["S_prob"],
            "P_method": pick_info["P_method"],
            "S_method": pick_info["S_method"],
            "pair_valid": pick_info["pair_valid"],
        })

        out_png = OUTPUT_DIR / "plots" / f"{station}_paper_enz_final.png"
        try:
            plot_station_paper_enz(st_display, p_tr, s_tr, pick_info, out_png, station)
        except Exception as e:
            print(f"[WARN] Gagal plot {station}: {e}")

    df = pd.DataFrame(rows).sort_values("station").reset_index(drop=True)

    csv_all = OUTPUT_DIR / "phasenet_picks_summary_final.csv"
    csv_valid = OUTPUT_DIR / "phasenet_valid_pairs_only_final.csv"

    df.to_csv(csv_all, index=False)
    df[df["pair_valid"] == True].to_csv(csv_valid, index=False)

    try:
        plot_summary_prob(
            df[df["pair_valid"] == True].copy(),
            OUTPUT_DIR / "summary_probabilities_final.png"
        )
    except Exception as e:
        print(f"[WARN] summary_probabilities gagal: {e}")

    try:
        plot_summary_sp(df, OUTPUT_DIR / "summary_sp_final.png")
    except Exception as e:
        print(f"[WARN] summary_sp gagal: {e}")

    print(f"[DONE] CSV all    : {csv_all}")
    print(f"[DONE] CSV valid  : {csv_valid}")
    print(f"[DONE] Plot folder: {OUTPUT_DIR / 'plots'}")


if __name__ == "__main__":
    main()
