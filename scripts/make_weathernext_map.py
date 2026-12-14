from datetime import datetime, timedelta, timezone
import os
import time
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import requests

# 1. 한반도 + 주변 해역 격자 (0.5도 간격 -> 31 x 15 = 465개 좌표)
LATS = np.arange(30.0, 44.5, 0.5)
LONS = np.arange(120.0, 135.5, 0.5)
LON2D, LAT2D = np.meshgrid(LONS, LATS)

FLAT_LATS = LAT2D.ravel()
FLAT_LONS = LON2D.ravel()

# 3일(72시간) 예보 기준: 1시간 간격(+001h ~ +072h) 72장 생성
TARGET_HOURS = list(range(1, 73, 1))

URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
CHUNK_SIZE = 60
OUT_DIR = "assets/weathernext_3d"


def request_with_retry(params, max_retries=4):
    retry_statuses = {429, 500, 502, 503, 504}
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(URL, params=params, timeout=(20, 120))
            if resp.status_code in retry_statuses and attempt < max_retries:
                wait_sec = 65 if resp.status_code == 429 else 10 * (attempt + 1)
                print(
                    f"[{resp.status_code}] Transient response. "
                    f"Sleeping {wait_sec}s before retry ({attempt + 1}/{max_retries})..."
                )
                time.sleep(wait_sec)
                continue
            if not resp.ok:
                print(f"[API Error {resp.status_code}]: {resp.text[:300]}")
                resp.raise_for_status()
            return resp.json()
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt < max_retries:
                wait_sec = 10 * (attempt + 1)
                print(
                    f"[Network/Timeout] {type(exc).__name__}: {exc}. "
                    f"Sleeping {wait_sec}s before retry ({attempt + 1}/{max_retries})..."
                )
                time.sleep(wait_sec)
                continue
            raise


def fetch_3day_hourly():
    n_lat, n_lon = len(LATS), len(LONS)
    total = len(FLAT_LATS)

    times_ref = None
    mslp_cube = None
    precip_1h_cube = None

    for start in range(0, total, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total)
        params = {
            "latitude": ",".join(f"{v:.2f}" for v in FLAT_LATS[start:end]),
            "longitude": ",".join(f"{v:.2f}" for v in FLAT_LONS[start:end]),
            "hourly": "pressure_msl,precipitation",
            "models": "google_weathernext3_ensemble_mean",
            "timezone": "UTC",
            "forecast_days": 3,
        }

        data = request_with_retry(params)
        records = data if isinstance(data, list) else [data]

        for offset, rec in enumerate(records):
            idx = start + offset
            r, c = divmod(idx, n_lon)
            hourly = rec.get("hourly", {})
            t_list = hourly.get("time", [])
            p_list = hourly.get("pressure_msl", [])
            pr_list = hourly.get("precipitation", [])

            if not t_list:
                continue

            if times_ref is None:
                times_ref = t_list
                t_len = len(times_ref)
                mslp_cube = np.full((t_len, n_lat, n_lon), np.nan, dtype=float)
                precip_1h_cube = np.zeros((t_len, n_lat, n_lon), dtype=float)

            t_len = len(times_ref)
            for ti in range(min(t_len, len(p_list))):
                if p_list[ti] is not None:
                    mslp_cube[ti, r, c] = float(p_list[ti])
            for ti in range(min(t_len, len(pr_list))):
                if pr_list[ti] is not None:
                    precip_1h_cube[ti, r, c] = max(0.0, float(pr_list[ti]))

        if end < total:
            time.sleep(2)

    return times_ref, mslp_cube, precip_1h_cube


def format_kma_time(dt_utc):
    """00UTC 14 DEC 2026 / 09KST 14 DEC 2026 포맷 반환"""
    dt_kst = dt_utc + timedelta(hours=9)
    utc_str = dt_utc.strftime("%HUTC %d %b %Y").upper()
    kst_str = dt_kst.strftime("%HKST %d %b %Y").upper()
    return utc_str, kst_str


def plot_1h_map(mslp_2d, precip_1h_2d, base_dt_utc, valid_dt_utc, step_h, out_path):
    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(9.2, 10.2), dpi=200)
    ax = plt.axes([0.05, 0.08, 0.84, 0.85], projection=proj)
    ax.set_extent([LONS.min(), LONS.max(), LATS.min(), LATS.max()], crs=proj)

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#ffffff", zorder=1)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f7f9fc", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.95, edgecolor="#222222", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.75, edgecolor="#444444", zorder=3)

    gl = ax.gridlines(draw_labels=True, linewidth=0.6, color="#888888", linestyle="--", alpha=0.6, zorder=2)
    gl.top_labels = False
    gl.right_labels = False

    # 1시간 강수량 컬러 구간 (0.1 mm 미만 투명)
    bounds = [0.1, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 80]
    colors = [
        "#d0e1f9", "#9ecae1", "#6baed6", "#3182bd",
        "#74c476", "#fee391", "#fec44f", "#fe9929",
        "#ec7014", "#cb181d",
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, ncolors=len(colors), clip=False)

    precip_masked = np.ma.masked_less(precip_1h_2d, 0.1)
    cf = ax.contourf(
        LON2D, LAT2D, precip_masked,
        levels=bounds, cmap=cmap, norm=norm,
        extend="max", transform=proj, zorder=2
    )

    valid_mslp = mslp_2d[~np.isnan(mslp_2d)]
    if valid_mslp.size > 0:
        min_p = int(np.floor(valid_mslp.min() / 2.0) * 2)
        max_p = int(np.ceil(valid_mslp.max() / 2.0) * 2)
        levels_p = np.arange(min_p, max_p + 2, 2)
        cs = ax.contour(
            LON2D, LAT2D, mslp_2d,
            levels=levels_p, colors="#111111", linewidths=1.1,
            transform=proj, zorder=4
        )
        ax.clabel(cs, fmt="%d", fontsize=8.5, inline=True, inline_spacing=3)

    cax = plt.axes([0.91, 0.08, 0.025, 0.85])
    cbar = plt.colorbar(cf, cax=cax, ticks=bounds)
    cbar.ax.tick_params(labelsize=8)

    # 상단 좌측 2단 헤더 (모델명 파란색 + 변수/구간 검정색)
    fig.text(0.05, 0.962, "WeatherNext 3 (0.5d)", fontsize=11.5, color="#0033cc", fontweight="bold", family="monospace")
    fig.text(
        0.05, 0.940,
        f"MSLP(hPa) and 1h Precipitation(mm) [{step_h - 1:03d} - {step_h:03d}]",
        fontsize=11, color="#111111", fontweight="bold", family="monospace"
    )

    # 하단 좌측(VALID: 유효시각) & 우측(TIME: 생성 기준시각)
    valid_utc_str, valid_kst_str = format_kma_time(valid_dt_utc)
    base_utc_str, base_kst_str = format_kma_time(base_dt_utc)

    fig.text(
        0.05, 0.036,
        f"VALID : {valid_utc_str}(+ {step_h:03d}h)",
        fontsize=10.5, color="#d60000", fontweight="bold", family="monospace"
    )
    fig.text(
        0.05, 0.014,
        f"        {valid_kst_str}(+ {step_h:03d}h)",
        fontsize=10.5, color="#111111", fontweight="bold", family="monospace"
    )

    fig.text(
        0.89, 0.036,
        f"TIME : {base_utc_str}",
        ha="right", fontsize=10.5, color="#d60000", fontweight="bold", family="monospace"
    )
    fig.text(
        0.89, 0.014,
        f"       {base_kst_str}",
        ha="right", fontsize=10.5, color="#111111", fontweight="bold", family="monospace"
    )

    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    times, mslp_cube, precip_1h_cube = fetch_3day_hourly()
    if not times or mslp_cube is None:
        raise RuntimeError("No hourly data returned from Open-Meteo.")

    # Open-Meteo 첫 번째 시간 슬롯(00h)을 모델 초기 기준 시각(TIME)으로 사용
    base_dt_utc = datetime.fromisoformat(times[0].replace("Z", "+00:00")).replace(tzinfo=timezone.utc)

    n_steps = len(times)
    for h in TARGET_HOURS:
        if h >= n_steps:
            continue
        valid_dt_utc = datetime.fromisoformat(times[h].replace("Z", "+00:00")).replace(tzinfo=timezone.utc)
        out_file = os.path.join(OUT_DIR, f"precip_1h_f{h:03d}.png")
        plot_1h_map(mslp_cube[h], precip_1h_cube[h], base_dt_utc, valid_dt_utc, h, out_file)
        print(f"Saved: {out_file}")

    # 단일 대표 파일(weathernext_precip_mslp.png)은 +001h 시점으로 동기화
    if n_steps > 1:
        v1_dt_utc = datetime.fromisoformat(times[1].replace("Z", "+00:00")).replace(tzinfo=timezone.utc)
        plot_1h_map(
            mslp_cube[1],
            precip_1h_cube[1],
            base_dt_utc,
            v1_dt_utc,
            1,
            "assets/weathernext_precip_mslp.png",
        )
        print("Saved: assets/weathernext_precip_mslp.png")


if __name__ == "__main__":
    main()
