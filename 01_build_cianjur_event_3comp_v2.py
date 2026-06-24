# -*- coding: utf-8 -*-
"""
Potong data harian Cianjur menjadi 1 file MiniSEED 3-komponen per stasiun.

Perbaikan dibanding script awal:
- membuat folder output dengan parents=True
- validasi komponen dari header trace, bukan nama file saja
- merge + sort + trim per stasiun
- opsi pad=True agar semua stasiun punya window sama panjang
- simpan ringkasan QC CSV

Contoh nama file input:
IA.ACJM.00.SHE.D.2022.325
IA.ACJM.00.SHN.D.2022.325
IA.ACJM.00.SHZ.D.2022.325
"""

from pathlib import Path
from collections import defaultdict
import csv

from obspy import read, Stream, UTCDateTime

# =========================================================
# KONFIGURASI
# =========================================================
BASE_DIR = Path(r"C:\Pelatihan Data Gempa\PhaseNet")
INPUT_DIR = BASE_DIR / "Input" / "Dataset_gempa_utama_cianjur"
OUTPUT_DIR = BASE_DIR / "Input" / "cianjur_event_3comp"

EVENT_TIME_UTC = UTCDateTime("2022-11-21T06:21:10")
PRE_EVENT_SEC = 60
POST_EVENT_SEC = 300

# komponen yang diterima untuk event 3C
REQUIRED_ENDINGS = ["E", "N", "Z"]
ACCEPTED_CHANNEL_PREFIX = ["SH", "BH", "HH", "EH"]

# True = semua stasiun dipaksa punya window sama, gap diisi 0
PAD_TO_FULL_WINDOW = True
FILL_VALUE = 0


def parse_filename(file_path: Path):
    parts = file_path.name.split(".")
    if len(parts) < 6:
        return None

    return {
        "network": parts[0],
        "station": parts[1],
        "location": parts[2],
        "channel_from_name": parts[3],
        "path": file_path
    }


def collect_station_files():
    station_groups = defaultdict(list)

    for file_path in INPUT_DIR.iterdir():
        if not file_path.is_file():
            continue

        info = parse_filename(file_path)
        if info is None:
            continue

        station_groups[info["station"]].append(info["path"])

    return station_groups


def pick_component_map(stream: Stream):
    """
    Pilih 1 trace terbaik untuk E, N, Z.
    Prioritas berdasarkan channel prefix: SH > BH > HH > EH.
    """
    candidates = {"E": [], "N": [], "Z": []}

    for tr in stream:
        ch = tr.stats.channel.upper()
        if len(ch) < 3:
            continue
        ending = ch[-1]
        prefix = ch[:2]
        if ending in candidates and prefix in ACCEPTED_CHANNEL_PREFIX:
            candidates[ending].append(tr)

    selected = {}
    for ending in REQUIRED_ENDINGS:
        if not candidates[ending]:
            continue
        # urutkan sesuai prioritas prefix
        ordered = sorted(
            candidates[ending],
            key=lambda tr: ACCEPTED_CHANNEL_PREFIX.index(tr.stats.channel[:2].upper())
            if tr.stats.channel[:2].upper() in ACCEPTED_CHANNEL_PREFIX else 999
        )
        selected[ending] = ordered[0]

    return selected


def process_station(station, file_list, qc_rows):
    print(f"\n=== PROSES STASIUN {station} ===")

    st = Stream()
    read_ok = 0
    read_fail = 0

    for fp in sorted(file_list):
        try:
            st += read(str(fp))
            read_ok += 1
            print(f"  [OK] {fp.name}")
        except Exception as exc:
            read_fail += 1
            print(f"  [GAGAL] {fp.name} -> {exc}")

    if len(st) == 0:
        print(f"  [SKIP] tidak ada trace yang berhasil dibaca.")
        qc_rows.append({
            "station": station,
            "status": "read_failed",
            "n_input_files": len(file_list),
            "n_read_ok": read_ok,
            "n_output_traces": 0,
            "output_file": "",
        })
        return

    st.sort()
    st.merge(method=1, fill_value=FILL_VALUE)

    comp_map = pick_component_map(st)
    missing = [c for c in REQUIRED_ENDINGS if c not in comp_map]
    if missing:
        print(f"  [SKIP] komponen tidak lengkap. Kurang: {missing}")
        qc_rows.append({
            "station": station,
            "status": f"missing_{''.join(missing)}",
            "n_input_files": len(file_list),
            "n_read_ok": read_ok,
            "n_output_traces": len(comp_map),
            "output_file": "",
        })
        return

    st3 = Stream([comp_map["E"], comp_map["N"], comp_map["Z"]]).copy()

    start_time = EVENT_TIME_UTC - PRE_EVENT_SEC
    end_time = EVENT_TIME_UTC + POST_EVENT_SEC

    st3.trim(
        starttime=start_time,
        endtime=end_time,
        pad=PAD_TO_FULL_WINDOW,
        fill_value=FILL_VALUE,
    )

    if len(st3) != 3:
        print(f"  [SKIP] hasil trim bukan 3 trace.")
        qc_rows.append({
            "station": station,
            "status": "trim_not_3trace",
            "n_input_files": len(file_list),
            "n_read_ok": read_ok,
            "n_output_traces": len(st3),
            "output_file": "",
        })
        return

    out_file = OUTPUT_DIR / f"{station}_event_3comp.mseed"
    st3.write(str(out_file), format="MSEED")
    print(f"  [SUKSES] disimpan: {out_file.name}")

    qc_rows.append({
        "station": station,
        "status": "ok",
        "n_input_files": len(file_list),
        "n_read_ok": read_ok,
        "n_output_traces": len(st3),
        "output_file": out_file.name,
    })


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Folder input :", INPUT_DIR)
    print("Folder output:", OUTPUT_DIR)
    print("Event UTC    :", EVENT_TIME_UTC)
    print("Window       :", f"-{PRE_EVENT_SEC} s sampai +{POST_EVENT_SEC} s")
    print("Pad full win :", PAD_TO_FULL_WINDOW)

    station_groups = collect_station_files()

    if not station_groups:
        print("[ERROR] Tidak ada file stasiun yang cocok.")
        return

    print(f"\nJumlah stasiun terdeteksi: {len(station_groups)}")

    qc_rows = []
    for station, file_list in sorted(station_groups.items()):
        process_station(station, file_list, qc_rows)

    qc_file = OUTPUT_DIR / "build_qc_summary.csv"
    with qc_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "station", "status", "n_input_files", "n_read_ok",
                "n_output_traces", "output_file"
            ]
        )
        writer.writeheader()
        writer.writerows(qc_rows)

    ok_count = sum(1 for r in qc_rows if r["status"] == "ok")
    print(f"\nSelesai. Berhasil: {ok_count}/{len(qc_rows)} stasiun")
    print(f"QC summary: {qc_file}")


if __name__ == "__main__":
    main()
