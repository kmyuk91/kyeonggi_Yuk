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

# 3일(72시간) 예보 기준: 3시간 간격(3, 6, ..., 72)으로 24장 생성
# 1시간 간격 72장을 모두 뽑으려면 list(range(1, 73, 1)) 로 변경
TARGET_HOURS = list(range(3, 73, 3))

URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
CHUNK_SIZE = 120
OUT_DIR = "assets/weathernext_3d"


def request_with_retry(params, max_retries=3):
    for attempt in range(max_retries + 1):
        resp = requests.get(URL, params=params, timeout=90)
        if resp.status_code == 429 and attempt < max_retries:
            wait_sec = 65
            print(f"[429] Rate limit reached. Sleeping {wait_sec}s (retry {attempt + 1}/{max_retries})...")
            time.sleep(wait_sec)
            continue
        if not resp.ok:
            print(f"[API Error {resp.status_code}]: {resp.text[:300]}")
            resp.raise_for_status()
        return resp.json()


def fetch_3day_hourly():
    """
    반환 형태:
      times: list[str] (길이 ~72, 1시간 간격)
      mslp_cube: ndarray (T, n_lat, n_lon)
      precip_1h_cube: ndarray (T, n_lat, n_lon)  # 각 스텝의 1시간 강수량(mm)
    """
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


def plot_1h_map(mslp_2d, precip_1h_2d, valid_utc, step_h, out_path):
    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(9.5, 10.0), dpi=220)
    ax = plt.axes([0.06, 0.08, 0.81, 0.85], projection=proj)
    ax.set_extent([LONS.min(), LONS.max(), LATS.min(), LATS.max()], crs=proj)

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#ffffff", zorder=1)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f7f9fc", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1.0, edgecolor="#222222", zorder=3)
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
            levels=levels_p, colors="#111111", linewidths=1.15,
            transform=proj, zorder=4
        )
        ax.clabel(cs, fmt="%d", fontsize=8.5, inline=True, inline_spacing=3)

    cax = plt.axes([0.89, 0.12, 0.03, 0.78])
    cbar = plt.colorbar(cf, cax=cax, ticks=bounds)
    cbar.set_label("1h Precip (mm/h)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        f"WeatherNext 3 | MSLP (hPa) & 1h Precip (+{step_h:02d}h)",
        loc="left", fontsize=11, fontweight="bold", pad=10
    )

    kst_str = ""
    if valid_utc:
        dt_utc = datetime.fromisoformat(valid_utc.replace("Z", "+00:00")).replace(tzinfo=timezone.utc)
        dt_kst = dt_utc + timedelta(hours=9)
        kst_str = dt_kst.strftime("%Y-%m-%d %H:%M KST")

    fig.text(
        0.06, 0.025,
        f"VALID: {valid_utc} UTC  /  {kst_str}  (1h Precip >= 0.1 mm)",
        fontsize=9, color="#b22222", fontweight="bold"
    )
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    times, mslp_cube, precip_1h_cube = fetch_3day_hourly()
    if not times or mslp_cube is None:
        raise RuntimeError("No hourly data returned from Open-Meteo.")

    n_steps = len(times)
    for h in TARGET_HOURS:
        idx = h  # 예보 시작(00h) 기준 +h 시간 인덱스
        if idx >= n_steps:
            continue
        out_file = os.path.join(OUT_DIR, f"precip_1h_f{h:03d}.png")
        plot_1h_map(mslp_cube[idx], precip_1h_cube[idx], times[idx], h, out_file)
        print(f"Saved: {out_file}")

    # 기존 단일 파일 경로도 최신(+03h 또는 첫 대상 시점)으로 동기화
    first_h = TARGET_HOURS[0]
    if first_h < n_steps:
        plot_1h_map(
            mslp_cube[first_h],
            precip_1h_cube[first_h],
            times[first_h],
            first_h,
            "assets/weathernext_precip_mslp.png",
        )
        print("Saved: assets/weathernext_precip_mslp.png")


if __name__ == "__main__":
    main()
