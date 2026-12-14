from datetime import datetime, timedelta, timezone
import os
import time
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import requests

# 1. 한반도 + 주변 해역 격자 설정 (위도 30~44N, 경도 120~135E, 1.0도 간격 -> 240개 좌표로 호출 최소화)
LATS = np.arange(30.0, 45.0, 1.0)
LONS = np.arange(120.0, 136.0, 1.0)
LON2D, LAT2D = np.meshgrid(LONS, LATS)

flat_lats = LAT2D.ravel()
flat_lons = LON2D.ravel()

# 누적 강수 구간 (인덱스 3~6 -> 3시간 누적)
ACCUM_START_IDX = 3
ACCUM_END_IDX = 6

# Open-Meteo Ensemble API (WeatherNext 3 Ensemble Mean)
URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
CHUNK_SIZE = 250


def request_with_retry(params, max_retries=2):
    for attempt in range(max_retries + 1):
        resp = requests.get(URL, params=params, timeout=60)
        if resp.status_code == 429 and attempt < max_retries:
            wait_sec = 65
            print(f"429 rate limit hit. Waiting {wait_sec}s before retry ({attempt + 1}/{max_retries})...")
            time.sleep(wait_sec)
            continue
        if not resp.ok:
            print(f"API Error [{resp.status_code}]: {resp.text[:300]}")
            resp.raise_for_status()
        return resp.json()


def fetch_grid_fields():
    n_lat, n_lon = len(LATS), len(LONS)
    mslp_grid = np.full((n_lat, n_lon), np.nan, dtype=float)
    precip_accum = np.zeros((n_lat, n_lon), dtype=float)
    valid_time_str = ""

    total = len(flat_lats)
    for start in range(0, total, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total)
        params = {
            "latitude": ",".join(f"{v:.2f}" for v in flat_lats[start:end]),
            "longitude": ",".join(f"{v:.2f}" for v in flat_lons[start:end]),
            "hourly": "pressure_msl,precipitation",
            "models": "google_weathernext3_ensemble_mean",
            "timezone": "UTC",
            "forecast_days": 2,
        }

        data = request_with_retry(params)
        records = data if isinstance(data, list) else [data]

        for offset, rec in enumerate(records):
            idx = start + offset
            r, c = divmod(idx, n_lon)
            hourly = rec.get("hourly", {})
            times = hourly.get("time", [])
            mslp = hourly.get("pressure_msl", [])
            precip = hourly.get("precipitation", [])

            if not times or len(mslp) <= ACCUM_END_IDX:
                continue

            if not valid_time_str:
                valid_time_str = times[ACCUM_END_IDX - 1]

            if mslp[ACCUM_END_IDX - 1] is not None:
                mslp_grid[r, c] = float(mslp[ACCUM_END_IDX - 1])

            p_slice = np.array(
                [0.0 if v is None else float(v) for v in precip[ACCUM_START_IDX:ACCUM_END_IDX]]
            )
            precip_accum[r, c] = np.nansum(p_slice)

        if end < total:
            time.sleep(5)

    return mslp_grid, precip_accum, valid_time_str


def plot_synoptic_map(mslp, precip, valid_utc, out_path="assets/weathernext_precip_mslp.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(9, 9.5), dpi=150)
    ax = plt.axes([0.05, 0.08, 0.82, 0.85], projection=proj)
    ax.set_extent([LONS.min(), LONS.max(), LATS.min(), LATS.max()], crs=proj)

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#ffffff", zorder=1)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#f7f9fc", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="#222222", zorder=3)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.7, edgecolor="#444444", zorder=3)

    gl = ax.gridlines(draw_labels=True, linewidth=0.6, color="#888888", linestyle="--", alpha=0.6, zorder=2)
    gl.top_labels = False
    gl.right_labels = False

    bounds = [0.25, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100]
    colors = [
        "#c6dbef", "#9ecae1", "#6baed6", "#4292c6",
        "#74c476", "#fee391", "#fec44f", "#fe9929",
        "#ec7014", "#cb181d",
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, ncolors=len(colors), clip=False)

    precip_masked = np.ma.masked_less(precip, 0.25)
    cf = ax.contourf(
        LON2D, LAT2D, precip_masked,
        levels=bounds, cmap=cmap, norm=norm,
        extend="max", transform=proj, zorder=2
    )

    valid_mslp = mslp[~np.isnan(mslp)]
    if valid_mslp.size > 0:
        min_p = int(np.floor(valid_mslp.min() / 2.0) * 2)
        max_p = int(np.ceil(valid_mslp.max() / 2.0) * 2)
        levels_p = np.arange(min_p, max_p + 2, 2)
        cs = ax.contour(
            LON2D, LAT2D, mslp,
            levels=levels_p, colors="#111111", linewidths=1.1,
            transform=proj, zorder=4
        )
        ax.clabel(cs, fmt="%d", fontsize=8, inline=True, inline_spacing=3)

    cax = plt.axes([0.89, 0.12, 0.03, 0.78])
    cbar = plt.colorbar(cf, cax=cax, ticks=bounds)
    cbar.set_label("Accum. Precip (mm)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title(
        f"WeatherNext 3 | MSLP (hPa) & Accum. Precip [{ACCUM_START_IDX:02d}-{ACCUM_END_IDX:02d}h]",
        loc="left", fontsize=11, fontweight="bold", pad=10
    )

    kst_str = ""
    if valid_utc:
        dt_utc = datetime.fromisoformat(valid_utc.replace("Z", "+00:00")).replace(tzinfo=timezone.utc)
        dt_kst = dt_utc + timedelta(hours=9)
        kst_str = dt_kst.strftime("%Y-%m-%d %H:%M KST")

    fig.text(0.05, 0.025, f"VALID: {valid_utc} UTC  /  {kst_str}  (Precip >= 0.25 mm)", fontsize=9, color="#b22222", fontweight="bold")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    mslp_data, precip_data, v_time = fetch_grid_fields()
    plot_synoptic_map(mslp_data, precip_data, v_time, out_path="assets/weathernext_precip_mslp.png")
