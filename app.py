from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from datetime import date
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Regime Identification | Streamlit app
# Structural breaks: exact dynamic programming + BIC
# -----------------------------------------------------------------------------

APP_TITLE = "Regime Identification"
MAX_UPLOAD_MB = 100
MAX_ANALYSIS_ROWS = 2500
DEFAULT_MIN_SEGMENT = 11

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A restrained visual system: high contrast, clear step cards, larger controls.
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
      :root {
        --ink: #172B3A;
        --muted: #5B6B78;
        --teal: #087F8C;
        --teal-dark: #076874;
        --canvas: #F4F7F9;
        --line: #D8E1E7;
        --gold: #D89A27;
      }
      html, body, [class*="css"] {
        font-family: 'DM Sans', 'Aptos', 'Segoe UI', sans-serif;
      }
      .stApp { background: var(--canvas); color: var(--ink); }
      [data-testid="stHeader"] { background: rgba(244,247,249,.92); }
      [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
      .block-container { max-width: 1360px; padding-top: 1.6rem; padding-bottom: 3rem; }
      h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
      h1 { font-weight: 700; font-size: clamp(2rem, 3vw, 2.8rem); }
      h2 { font-size: 1.35rem; font-weight: 700; }
      h3 { font-size: 1.05rem; font-weight: 700; }
      p, label, .stMarkdown { color: var(--ink); }
      [data-testid="stCaptionContainer"] { color: var(--muted); }
      div[data-testid="stMetric"] {
        background: white; border: 1px solid var(--line); border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 2px 8px rgba(23,43,58,.035);
      }
      div[data-testid="stMetricLabel"] { color: var(--muted); font-weight: 600; }
      div[data-testid="stMetricValue"] { color: var(--ink); font-weight: 700; }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF; border-color: var(--line); border-radius: 16px;
      }
      .hero {
        padding: 1.35rem 1.5rem 1.2rem; margin-bottom: 1rem; border-radius: 18px;
        background: linear-gradient(120deg, #E8F4F5 0%, #FFFFFF 70%);
        border: 1px solid #D4E7E9;
      }
      .hero-kicker {
        color: var(--teal-dark); text-transform: uppercase; letter-spacing: .12em;
        font-size: .76rem; font-weight: 700; margin-bottom: .35rem;
      }
      .hero-sub { color: var(--muted); font-size: 1rem; margin-top: -.45rem; margin-bottom: .2rem; }
      .stepbar { display: flex; gap: .55rem; margin: .55rem 0 1.25rem; flex-wrap: wrap; }
      .step {
        border: 1px solid var(--line); border-radius: 999px; padding: .43rem .8rem;
        font-size: .82rem; font-weight: 600; color: var(--muted); background: white;
      }
      .step.active { border-color: var(--teal); color: var(--teal-dark); background: #E7F4F5; }
      .step.done { color: #176B56; border-color: #B7DCCF; background: #EFF8F4; }
      .section-label { color: var(--teal-dark); font-weight: 700; font-size: .77rem; letter-spacing: .1em; text-transform: uppercase; }
      .help-card { border: 1px solid var(--line); background: white; border-radius: 12px; padding: 12px 14px; color: var(--muted); }
      .stButton > button[kind="primary"] { background: var(--teal); border-color: var(--teal); border-radius: 10px; min-height: 2.85rem; font-weight: 700; }
      .stButton > button[kind="primary"]:hover { background: var(--teal-dark); border-color: var(--teal-dark); }
      .stDownloadButton > button { border-radius: 10px; min-height: 2.65rem; font-weight: 600; }
      [data-testid="stFileUploader"] section { border-radius: 12px; }
      [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
      div[data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def stepbar(active: int) -> None:
    labels = ["1  Upload", "2  Set window", "3  Choose method", "4  Review outputs"]
    bits = []
    for i, label in enumerate(labels, start=1):
        state = "done" if i < active else ("active" if i == active else "")
        bits.append(f'<span class="step {state}">{label}</span>')
    st.markdown('<div class="stepbar">' + "".join(bits) + "</div>", unsafe_allow_html=True)


def unique_columns(columns: list[Any]) -> list[str]:
    """Convert labels to strings and disambiguate duplicate headings."""
    used: dict[str, int] = {}
    result = []
    for value in columns:
        base = str(value).strip() or "Unnamed column"
        count = used.get(base, 0)
        used[base] = count + 1
        result.append(base if count == 0 else f"{base} ({count + 1})")
    return result


def read_upload(file_name: str, file_bytes: bytes) -> tuple[list[str], dict[str, pd.DataFrame]]:
    suffix = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    if suffix == "csv":
        try:
            frame = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            frame = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
        frame.columns = unique_columns(list(frame.columns))
        return ["CSV data"], {"CSV data": frame}
    if suffix in {"xlsx", "xlsm"}:
        book = pd.ExcelFile(io.BytesIO(file_bytes))
        sheets = {}
        for sheet in book.sheet_names:
            frame = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet)
            frame.columns = unique_columns(list(frame.columns))
            sheets[sheet] = frame
        return book.sheet_names, sheets
    if suffix == "xls":
        raise ValueError("Legacy .xls files are not enabled. Save the workbook as .xlsx and upload it again.")
    raise ValueError("Use a .xlsx, .xlsm, or .csv file.")


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse mixed date values consistently, including timezone-bearing strings."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    try:
        return parsed.dt.tz_convert(None)
    except (AttributeError, TypeError):
        return pd.to_datetime(series, errors="coerce")


def parse_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= 3:
        return numeric
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"^[₹$€£]\s*", "", regex=True)
    cleaned = cleaned.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def get_date_candidates(frame: pd.DataFrame) -> tuple[list[str], dict[str, pd.Series]]:
    options: list[str] = []
    parsed: dict[str, pd.Series] = {}
    threshold = max(3, int(math.ceil(len(frame) * 0.60)))
    for column in frame.columns:
        candidate = parse_dates(frame[column])
        if int(candidate.notna().sum()) >= threshold and candidate.nunique(dropna=True) >= 2:
            options.append(column)
            parsed[column] = candidate
    return options, parsed


def get_numeric_candidates(frame: pd.DataFrame, date_col: str) -> tuple[list[str], dict[str, pd.Series]]:
    options: list[str] = []
    numeric: dict[str, pd.Series] = {}
    for column in frame.columns:
        if column == date_col:
            continue
        values = parse_numeric(frame[column])
        if int(values.notna().sum()) >= 3 and values.nunique(dropna=True) >= 2:
            options.append(column)
            numeric[column] = values
    return options, numeric


def infer_cadence(dates: pd.Series) -> str:
    values = pd.Series(pd.to_datetime(dates).dropna().sort_values().unique())
    if len(values) < 3:
        return "Not enough dates to infer cadence"
    days = np.diff(values.values).astype("timedelta64[D]").astype(int)
    median_days = float(np.median(days))
    if 0.8 <= median_days <= 1.2:
        return "Daily-like"
    if 5.0 <= median_days <= 9.0:
        return "Weekly-like"
    if 26.0 <= median_days <= 35.0:
        return "Monthly-like"
    return f"Irregular (median gap {median_days:.0f} days)"


def create_series(
    frame: pd.DataFrame,
    date_values: pd.Series,
    kpi_values: pd.Series,
    date_column: str,
    kpi_column: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    working = pd.DataFrame({"date": date_values, "kpi": kpi_values})
    total_rows = len(working)
    valid_dates = working["date"].notna().sum()
    valid_pairs = working.dropna(subset=["date", "kpi"]).copy()
    dropped = total_rows - len(valid_pairs)
    duplicate_date_rows = int(valid_pairs["date"].duplicated(keep=False).sum())
    # Repeated timestamps are combined by sum because KPI columns are typically flows.
    series = (
        valid_pairs.groupby("date", as_index=False, sort=True)["kpi"]
        .sum(min_count=1)
        .dropna(subset=["kpi"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    details = {
        "rows_in_sheet": total_rows,
        "rows_with_dates": int(valid_dates),
        "usable_rows": int(len(valid_pairs)),
        "dropped_rows": int(dropped),
        "duplicate_date_rows": duplicate_date_rows,
        "date_column": date_column,
        "kpi_column": kpi_column,
        "sheet": "",
        "date_min_full": pd.to_datetime(date_values.dropna().min()) if valid_dates else None,
        "date_max_full": pd.to_datetime(date_values.dropna().max()) if valid_dates else None,
        "date_min_valid": series["date"].min() if len(series) else None,
        "date_max_valid": series["date"].max() if len(series) else None,
        "cadence": infer_cadence(series["date"]) if len(series) else "Unknown",
    }
    return series, details


def segment_cost_matrix(y: np.ndarray, min_size: int, model: str) -> np.ndarray:
    """Return a matrix where cost[start, end] is segment SSE on [start, end)."""
    n = len(y)
    cost = np.full((n + 1, n + 1), np.inf, dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    prefix_y = np.concatenate(([0.0], np.cumsum(y, dtype=np.float64)))
    prefix_y2 = np.concatenate(([0.0], np.cumsum(y * y, dtype=np.float64)))

    if model == "piecewise_linear":
        prefix_x = np.concatenate(([0.0], np.cumsum(idx)))
        prefix_x2 = np.concatenate(([0.0], np.cumsum(idx * idx)))
        prefix_xy = np.concatenate(([0.0], np.cumsum(idx * y)))

    for end in range(min_size, n + 1):
        starts = np.arange(0, end - min_size + 1, dtype=int)
        lengths = (end - starts).astype(np.float64)
        sy = prefix_y[end] - prefix_y[starts]
        sy2 = prefix_y2[end] - prefix_y2[starts]
        centered_y2 = sy2 - (sy * sy / lengths)

        if model == "piecewise_constant":
            values = centered_y2
        else:
            sx = prefix_x[end] - prefix_x[starts]
            sx2 = prefix_x2[end] - prefix_x2[starts]
            sxy = prefix_xy[end] - prefix_xy[starts]
            centered_x2 = sx2 - (sx * sx / lengths)
            centered_xy = sxy - (sx * sy / lengths)
            slope_ss = np.divide(
                centered_xy * centered_xy,
                centered_x2,
                out=np.zeros_like(centered_xy),
                where=centered_x2 > 0,
            )
            values = centered_y2 - slope_ss

        # Floating-point subtraction can produce tiny negative SSE values.
        cost[starts, end] = np.maximum(values, 0.0)
    return cost


def dynamic_programming_scan(
    dates: pd.Series,
    y: np.ndarray,
    model: str,
    min_segment: int,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list[int]]:
    """Scan every feasible segment count and choose the minimum-BIC partition."""
    n = len(y)
    max_segments = n // min_segment
    if max_segments < 1:
        raise ValueError(f"Need at least {min_segment} usable observations for this minimum segment length.")

    costs = segment_cost_matrix(y, min_segment, model)
    dp = np.full((max_segments + 1, n + 1), np.inf, dtype=np.float64)
    previous = np.full((max_segments + 1, n + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0

    for count in range(1, max_segments + 1):
        first_end = count * min_segment
        for end in range(first_end, n + 1):
            first_start = (count - 1) * min_segment
            last_start = end - min_segment
            starts = np.arange(first_start, last_start + 1, dtype=int)
            candidates = dp[count - 1, starts] + costs[starts, end]
            best_local = int(np.argmin(candidates))
            dp[count, end] = candidates[best_local]
            previous[count, end] = starts[best_local]

    rows: list[dict[str, Any]] = []
    partitions: dict[int, list[tuple[int, int]]] = {}
    eps = np.finfo(np.float64).tiny

    for segments in range(1, max_segments + 1):
        sse = float(dp[segments, n])
        if not np.isfinite(sse):
            continue
        coefficient_count = segments * (1 if model == "piecewise_constant" else 2)
        parameter_count = coefficient_count + 1  # residual variance
        bic = n * np.log(max(sse, eps) / n) + parameter_count * np.log(n)

        bounds: list[tuple[int, int]] = []
        end = n
        for count in range(segments, 0, -1):
            start = int(previous[count, end])
            if start < 0:
                raise RuntimeError("The selected segmentation could not be reconstructed.")
            bounds.append((start, end))
            end = start
        bounds.reverse()
        partitions[segments] = bounds
        break_indices = [start for start, _ in bounds[1:]]
        break_dates = [pd.Timestamp(dates.iloc[i]).strftime("%Y-%m-%d") for i in break_indices]
        rows.append({
            "model": model,
            "break_count": segments - 1,
            "segment_count": segments,
            "sse": sse,
            "bic": float(bic),
            "break_dates": "; ".join(break_dates),
            "break_indices": "; ".join(str(i) for i in break_indices),
        })

    scan = pd.DataFrame(rows)
    if scan.empty:
        raise ValueError("No feasible segmentation was found for this window.")

    selected_row = scan.loc[scan["bic"].idxmin()]
    selected_segments = int(selected_row["segment_count"])
    selected_bounds = partitions[selected_segments]
    selected_breaks = [start for start, _ in selected_bounds[1:]]
    scan["selected_by_bic"] = scan["segment_count"].eq(selected_segments)

    fitted = np.full(n, np.nan, dtype=np.float64)
    segment_rows: list[dict[str, Any]] = []
    for segment_number, (start, end) in enumerate(selected_bounds, start=1):
        chunk_y = y[start:end]
        if model == "piecewise_constant":
            fit_start = fit_end = float(np.mean(chunk_y))
            slope = 0.0
            fitted[start:end] = fit_start
        else:
            x = np.arange(end - start, dtype=np.float64)
            design = np.column_stack([np.ones(len(x)), x])
            coefficients, *_ = np.linalg.lstsq(design, chunk_y, rcond=None)
            fit_start = float(coefficients[0])
            fit_end = float(coefficients[0] + coefficients[1] * x[-1])
            slope = float(coefficients[1])
            fitted[start:end] = design @ coefficients
        residuals = chunk_y - fitted[start:end]
        segment_rows.append({
            "model": model,
            "segment": segment_number,
            "start_date": pd.Timestamp(dates.iloc[start]).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp(dates.iloc[end - 1]).strftime("%Y-%m-%d"),
            "weeks_or_observations": int(end - start),
            "mean_kpi": float(np.mean(chunk_y)),
            "slope_per_observation": slope,
            "fitted_start": fit_start,
            "fitted_end": fit_end,
            "segment_sse": float(np.sum(residuals * residuals)),
        })
    return scan, pd.DataFrame(segment_rows), fitted, selected_breaks


def robust_outlier_dates(dates: pd.Series, y: np.ndarray) -> list[str]:
    median = float(np.median(y))
    mad = float(np.median(np.abs(y - median)))
    if mad <= 0:
        return []
    robust_z = 0.6745 * (y - median) / mad
    indices = np.flatnonzero(np.abs(robust_z) >= 5.0)
    return [pd.Timestamp(dates.iloc[i]).strftime("%Y-%m-%d") for i in indices[:10]]


def make_analysis_chart(
    data: pd.DataFrame,
    fit_by_model: dict[str, np.ndarray],
    breaks_by_model: dict[str, list[int]],
    scan_df: pd.DataFrame,
) -> tuple[bytes, bytes]:
    colors = {"piecewise_constant": "#D4941D", "piecewise_linear": "#087F8C"}
    labels = {"piecewise_constant": "Piecewise-constant fit", "piecewise_linear": "Piecewise-linear fit"}
    dates = data["date"]
    actual = data["kpi"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12.5, 5.5), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(dates, actual, color="#172B3A", linewidth=2.15, label="Actual KPI", zorder=4)
    for model, fitted in fit_by_model.items():
        ax.plot(dates, fitted, color=colors[model], linewidth=2.6, label=labels[model], zorder=3)
        for position, index in enumerate(breaks_by_model[model]):
            ax.axvline(
                dates.iloc[index], color=colors[model], linestyle="--", linewidth=1.4,
                alpha=.80, label=f"{model.replace('_', ' ').title()} break" if position == 0 else None,
                zorder=2,
            )
    ax.set_title("KPI regimes and BIC-selected break dates", loc="left", fontsize=15, fontweight="bold", color="#172B3A", pad=14)
    ax.set_ylabel("KPI", color="#526273")
    ax.set_xlabel("Date", color="#526273")
    ax.grid(axis="y", color="#DFE6EA", linewidth=.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5DC")
    ax.tick_params(colors="#526273")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=9))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(frameon=False, ncol=2, loc="upper left")
    chart_buf = io.BytesIO()
    fig.savefig(chart_buf, format="png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.5), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for model, group in scan_df.groupby("model", sort=False):
        color = colors[model]
        ax.plot(group["break_count"], group["bic"], marker="o", markersize=4, linewidth=2, color=color,
                label=model.replace("_", " ").title())
        chosen = group[group["selected_by_bic"]]
        if not chosen.empty:
            ax.scatter(chosen["break_count"], chosen["bic"], s=90, color=color, edgecolor="white", linewidth=1.4, zorder=5)
    ax.set_title("Break-count selection by BIC (lower is preferred)", loc="left", fontsize=14, fontweight="bold", color="#172B3A", pad=12)
    ax.set_xlabel("Number of breaks")
    ax.set_ylabel("BIC")
    ax.grid(axis="y", color="#DFE6EA", linewidth=.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5DC")
    ax.tick_params(colors="#526273")
    ax.legend(frameon=False)
    bic_buf = io.BytesIO()
    fig.savefig(bic_buf, format="png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return chart_buf.getvalue(), bic_buf.getvalue()


def build_notes(
    config: dict[str, Any],
    details: dict[str, Any],
    scan: pd.DataFrame,
    segments: pd.DataFrame,
    warnings: list[str],
) -> str:
    lines = [
        "REGIME IDENTIFICATION - ANALYSIS NOTES",
        "=======================================",
        f"Workbook: {config['file_name']}",
        f"Sheet: {config['sheet']}",
        f"Date column: {config['date_column']}",
        f"KPI: {config['kpi_column']}",
        f"Analysis window: {config['window_start']} to {config['window_end']}",
        f"Time aggregation: {config['aggregation']}",
        f"Method choice: {config['method_choice']}",
        f"Minimum segment length: {config['min_segment']} observations",
        f"Rows in selected series: {len(config['series'])}",
        "",
        "METHOD",
        "------",
        "For each feasible segment count, exact dynamic programming minimizes the sum of squared errors (SSE) for the selected segment shape. The app then selects the count with the lowest implemented BIC: n*ln(SSE/n) + q*ln(n). q counts segment coefficients plus one residual-variance term; searched break-date locations are not separately included in q.",
        "Piecewise-constant segments have one level per segment. Piecewise-linear segments have an independent intercept and slope per segment; the fit is not constrained to be continuous at breaks.",
        "",
        "BIC-SELECTED RESULTS",
        "--------------------",
    ]
    for _, row in scan[scan["selected_by_bic"]].iterrows():
        lines.append(f"{row['model']}: {int(row['break_count'])} break(s), BIC={row['bic']:.3f}, dates={row['break_dates'] or 'none'}")
    lines.extend(["", "SELECTED SEGMENTS", "-----------------"])
    for _, row in segments.iterrows():
        lines.append(
            f"{row['model']} segment {int(row['segment'])}: {row['start_date']} to {row['end_date']}; "
            f"n={int(row['weeks_or_observations'])}; mean KPI={row['mean_kpi']:.3f}; "
            f"slope/observation={row['slope_per_observation']:.4f}"
        )
    lines.extend([
        "",
        "INTERPRETATION",
        "--------------",
        "A breakpoint is an estimated boundary in the KPI pattern. It is not a causal estimate, a significance test, or evidence that a specific marketing activity caused the change. Check candidate dates against business events and repeat the analysis under reasonable window, aggregation, and minimum-length choices.",
        "",
        "WARNINGS",
        "--------",
    ])
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("No automatic data-quality warnings were raised. This does not establish that the model assumptions are satisfied.")
    return "\n".join(lines)


def create_zip(
    scan: pd.DataFrame,
    segments: pd.DataFrame,
    chart_png: bytes,
    bic_png: bytes,
    notes: str,
    config: dict[str, Any],
) -> bytes:
    buffer = io.BytesIO()
    safe_config = {key: value for key, value in config.items() if key != "series"}
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("break_count_scan.csv", scan.to_csv(index=False))
        archive.writestr("selected_regime_segments.csv", segments.to_csv(index=False))
        archive.writestr("kpi_regimes.png", chart_png)
        archive.writestr("bic_break_count_scan.png", bic_png)
        archive.writestr("analysis_notes_and_warnings.txt", notes)
        archive.writestr("run_configuration.json", json.dumps(safe_config, indent=2, default=str))
    return buffer.getvalue()


def prepare_analysis(
    series: pd.DataFrame,
    aggregation: str,
    start: date,
    end: date,
) -> pd.DataFrame:
    selected = series[series["date"].dt.date.between(start, end)].copy()
    if aggregation == "Weekly sum (weeks ending Sunday)":
        selected = (
            selected.set_index("date")["kpi"]
            .resample("W-SUN")
            .sum(min_count=1)
            .dropna()
            .rename("kpi")
            .reset_index()
        )
    return selected.sort_values("date").reset_index(drop=True)


def render_downloads(result: dict[str, Any]) -> None:
    st.markdown("### Download your results")
    st.caption("Download the complete run as one ZIP, or choose an output below.")
    a, b, c = st.columns([1.25, 1, 1])
    a.download_button(
        "Download all outputs · ZIP",
        data=result["zip"],
        file_name="regime_identification_outputs.zip",
        mime="application/zip",
        type="primary",
        use_container_width=True,
    )
    b.download_button(
        "KPI chart · PNG",
        data=result["chart_png"],
        file_name="kpi_regimes.png",
        mime="image/png",
        use_container_width=True,
    )
    c.download_button(
        "BIC scan chart · PNG",
        data=result["bic_png"],
        file_name="bic_break_count_scan.png",
        mime="image/png",
        use_container_width=True,
    )
    a, b, c = st.columns(3)
    a.download_button(
        "Break-count scan · CSV",
        data=result["scan"].to_csv(index=False).encode("utf-8"),
        file_name="break_count_scan.csv",
        mime="text/csv",
        use_container_width=True,
    )
    b.download_button(
        "Selected regimes · CSV",
        data=result["segments"].to_csv(index=False).encode("utf-8"),
        file_name="selected_regime_segments.csv",
        mime="text/csv",
        use_container_width=True,
    )
    c.download_button(
        "Justification and warnings · TXT",
        data=result["notes"].encode("utf-8"),
        file_name="analysis_notes_and_warnings.txt",
        mime="text/plain",
        use_container_width=True,
    )


# -----------------------------------------------------------------------------
# Page header and staged workflow
# -----------------------------------------------------------------------------

st.markdown(
    '<div class="hero"><div class="hero-kicker">Structural break analysis</div>'
    '<h1 style="margin:0 0 .35rem 0">Regime Identification</h1>'
    '<div class="hero-sub">Upload a KPI history, choose the time window and break model, then download an explainable analysis package.</div></div>',
    unsafe_allow_html=True,
)

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "upload_fingerprint" not in st.session_state:
    st.session_state.upload_fingerprint = None

with st.sidebar:
    st.markdown("## Run guide")
    st.markdown("**1 · Upload**  Excel workbook or CSV")
    st.markdown("**2 · Set window**  Detected, custom, or full history")
    st.markdown("**3 · Choose method**  Constant, linear, or both")
    st.markdown("**4 · Review**  Charts, tables, notes, and downloads")
    st.divider()
    st.markdown("### What this app does")
    st.caption("It detects changes in one KPI series at a time. A detected break describes a pattern; it does not identify a cause or measure marketing contribution.")
    st.caption("Current methods: exact dynamic programming with BIC selection for piecewise-constant and piecewise-linear segments.")

file_obj = st.file_uploader(
    "Upload your dataset",
    type=["xlsx", "xlsm", "csv"],
    help="Excel workbook (.xlsx or .xlsm) or a CSV file. Maximum upload size: 100 MB.",
)

if file_obj is None:
    stepbar(1)
    with st.container(border=True):
        st.markdown('<div class="section-label">Step 1 of 4</div>', unsafe_allow_html=True)
        st.subheader("Start with your data")
        st.write("Choose a workbook or CSV. The app will identify date-like and numeric columns, then show you the detected coverage before you run anything.")
        st.info("For weekly marketing data, use a date column and a numeric KPI such as revenue, sales, or orders. Spend columns can also be analyzed as separate KPIs.")
    st.stop()

file_bytes = file_obj.getvalue()
if len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
    st.error(f"This file is larger than {MAX_UPLOAD_MB} MB. Reduce its size and upload it again.")
    st.stop()

fingerprint = hashlib.sha256(file_bytes).hexdigest()[:12]
if st.session_state.upload_fingerprint != fingerprint:
    st.session_state.analysis_result = None
    st.session_state.upload_fingerprint = fingerprint

try:
    sheet_names, sheet_frames = read_upload(file_obj.name, file_bytes)
except Exception as exc:
    st.error(f"I could not read this upload. {exc}")
    st.stop()

stepbar(2 if st.session_state.analysis_result is None else 4)

with st.container(border=True):
    st.markdown('<div class="section-label">Step 2 of 4 · Dataset and window</div>', unsafe_allow_html=True)
    if len(sheet_names) > 1:
        sheet_name = st.selectbox("Choose a worksheet", sheet_names, key=f"sheet_{fingerprint}")
    else:
        sheet_name = sheet_names[0]
    raw = sheet_frames[sheet_name]
    if raw.empty:
        st.error("The selected sheet has no rows.")
        st.stop()

    date_options, parsed_date_map = get_date_candidates(raw)
    if not date_options:
        st.error("I could not identify a date column. Check that the sheet includes a column with parseable dates.")
        st.stop()
    preferred = [name for name in date_options if name.strip().lower() in {"date", "week_start", "week_start_date", "week", "week ending", "week_end"}]
    date_default = date_options.index(preferred[0]) if preferred else 0
    date_column = st.selectbox("Date column", date_options, index=date_default, key=f"date_{fingerprint}_{sheet_name}")

    numeric_options, numeric_map = get_numeric_candidates(raw, date_column)
    if not numeric_options:
        st.error("I could not identify a numeric KPI. Check that at least one column contains numeric values.")
        st.stop()
    kpi_preferred = [name for name in numeric_options if name.strip().lower() in {"total_sales", "revenue", "total_revenue", "orders", "total_orders", "leads"}]
    kpi_default = numeric_options.index(kpi_preferred[0]) if kpi_preferred else 0
    kpi_column = st.selectbox("KPI to analyze", numeric_options, index=kpi_default, key=f"kpi_{fingerprint}_{sheet_name}_{date_column}")

    series, details = create_series(raw, parsed_date_map[date_column], numeric_map[kpi_column], date_column, kpi_column)
    details["sheet"] = sheet_name
    if series.empty:
        st.error("No rows have both a valid date and a numeric KPI value.")
        st.stop()

    detected_start = pd.Timestamp(series["date"].min()).date()
    detected_end = pd.Timestamp(series["date"].max()).date()
    full_start = pd.Timestamp(details["date_min_full"]).date()
    full_end = pd.Timestamp(details["date_max_full"]).date()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Usable observations", f"{len(series):,}")
    m2.metric("Detected KPI range", detected_start.strftime("%d %b %Y"))
    m3.metric("Through", detected_end.strftime("%d %b %Y"))
    m4.metric("Detected cadence", details["cadence"])

    with st.expander("Preview the dataset and detected fields", expanded=False):
        field_summary = pd.DataFrame({
            "Column": raw.columns.astype(str),
            "Detected type": [str(dtype) for dtype in raw.dtypes],
            "Non-empty rows": [int(raw[col].notna().sum()) for col in raw.columns],
            "Distinct values": [int(raw[col].nunique(dropna=True)) for col in raw.columns],
        })
        st.dataframe(field_summary, use_container_width=True, hide_index=True)
        st.dataframe(raw.head(8), use_container_width=True, hide_index=True)

    st.markdown("**Select the analysis window**")
    window_choice = st.radio(
        "Window",
        ["Detected range", "Custom date range", "All time"],
        horizontal=True,
        label_visibility="collapsed",
        help="Detected range uses the first and last usable KPI dates. All time uses the full parsed date-column coverage, then keeps rows with usable KPI values.",
        key=f"window_choice_{fingerprint}_{sheet_name}",
    )
    if window_choice == "Custom date range":
        date_range = st.date_input(
            "Choose start and end dates",
            value=(detected_start, detected_end),
            min_value=full_start,
            max_value=full_end,
            key=f"custom_range_{fingerprint}_{sheet_name}",
        )
        if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
            st.warning("Choose both a start and end date to continue.")
            st.stop()
        window_start, window_end = date_range
    elif window_choice == "All time":
        window_start, window_end = full_start, full_end
    else:
        window_start, window_end = detected_start, detected_end

    aggregation = st.radio(
        "Time handling",
        ["Weekly sum (weeks ending Sunday)", "Keep dates as provided"],
        horizontal=True,
        index=0,
        help="Weekly sum is recommended when input rows are daily and the business question is weekly. Repeated dates are summed in either mode.",
        key=f"aggregation_{fingerprint}_{sheet_name}",
    )

    analysis_data = prepare_analysis(series, aggregation, window_start, window_end)
    n_analysis = len(analysis_data)
    st.caption(f"Window contains {n_analysis:,} usable observations after date filtering and time handling.")

with st.container(border=True):
    st.markdown('<div class="section-label">Step 3 of 4 · Method and controls</div>', unsafe_allow_html=True)
    method_choice = st.radio(
        "Choose the structural-break model",
        ["Both methods", "Piecewise-constant only", "Piecewise-linear only"],
        horizontal=True,
        help="Constant segments detect level shifts. Linear segments detect changes in trend. Both runs each specification independently.",
        key=f"method_{fingerprint}_{sheet_name}",
    )
    with st.expander("Analysis controls", expanded=False):
        min_segment = st.number_input(
            "Minimum observations in each regime",
            min_value=2,
            max_value=260,
            value=DEFAULT_MIN_SEGMENT,
            step=1,
            help="The default is 11 observations. It represents 11 weeks only when the selected data are weekly.",
            key=f"minseg_{fingerprint}_{sheet_name}",
        )
        st.caption("The algorithm scans all feasible segment counts and selects the count with the lowest implemented BIC. The break-count scan will be included in your downloads.")

    too_short = n_analysis < int(min_segment)
    too_large = n_analysis > MAX_ANALYSIS_ROWS
    enough_for_break = n_analysis >= 2 * int(min_segment)
    if too_short:
        st.error(f"This window has {n_analysis} observations; at least {int(min_segment)} are needed for one valid regime.")
    elif too_large:
        st.error(f"This window has {n_analysis:,} observations. The exact scan is limited to {MAX_ANALYSIS_ROWS:,} to control memory and runtime. Aggregate the data to weeks or months, or narrow the date window.")
    elif not enough_for_break:
        st.warning("This window can fit one regime but is too short to allow a break with the current minimum length. The scan will report a zero-break result.")

    run_col, next_col = st.columns([1, 4])
    run_clicked = run_col.button(
        "Run analysis",
        type="primary",
        use_container_width=True,
        disabled=too_short or too_large,
        key=f"run_{fingerprint}_{sheet_name}",
    )
    next_col.caption("The analysis runs in this hosted app session. Keep this page open until the progress steps finish.")

current_config_key = hashlib.sha256(json.dumps({
    "fingerprint": fingerprint,
    "sheet": sheet_name,
    "date_column": date_column,
    "kpi_column": kpi_column,
    "window_choice": window_choice,
    "start": str(window_start),
    "end": str(window_end),
    "aggregation": aggregation,
    "method_choice": method_choice,
    "min_segment": int(min_segment),
}, sort_keys=True).encode("utf-8")).hexdigest()

if st.session_state.analysis_result is not None and st.session_state.analysis_result.get("analysis_key") != current_config_key:
    st.session_state.analysis_result = None

if run_clicked:
    y = analysis_data["kpi"].to_numpy(dtype=np.float64)
    dates = analysis_data["date"].reset_index(drop=True)
    models = {
        "Both methods": ["piecewise_constant", "piecewise_linear"],
        "Piecewise-constant only": ["piecewise_constant"],
        "Piecewise-linear only": ["piecewise_linear"],
    }[method_choice]
    friendly = {"piecewise_constant": "Piecewise-constant", "piecewise_linear": "Piecewise-linear"}
    warnings: list[str] = []
    if details["dropped_rows"]:
        warnings.append(f"{details['dropped_rows']} row(s) were excluded because the selected date or KPI value was missing or invalid.")
    if details["duplicate_date_rows"]:
        warnings.append(f"Repeated date rows were summed ({details['duplicate_date_rows']} rows belonged to duplicate dates). Confirm that summing is appropriate for this KPI.")
    if aggregation == "Keep dates as provided" and details["cadence"].startswith("Daily"):
        warnings.append("The selected series appears daily. Minimum segment length is counted in rows, not weeks; consider weekly aggregation if weekly regimes are the goal.")
    spikes = robust_outlier_dates(dates, y)
    if spikes:
        warnings.append("Potential extreme KPI observations by a robust screen (not removed): " + ", ".join(spikes) + ". Check these dates against source data and business events.")
    if n_analysis < 2 * int(min_segment):
        warnings.append("The selected window is too short to fit a break under the current minimum segment length; only the no-break model is feasible.")
    if len(dates) >= 3:
        gaps = np.diff(dates.values).astype("timedelta64[D]").astype(int)
        if np.any(gaps > max(14, int(np.median(gaps) * 2.5))):
            warnings.append("The selected dates contain large gaps. The method treats remaining observations as consecutive positions; it does not impute missing periods.")
    warnings.append("No seasonal adjustment, campaign controls, or marketing predictors are included. The output describes the KPI pattern and does not establish causes.")

    scan_parts = []
    segment_parts = []
    fit_by_model: dict[str, np.ndarray] = {}
    breaks_by_model: dict[str, list[int]] = {}
    progress = st.status("Preparing analysis…", expanded=True)
    try:
        progress.write("1 of 4 · Checking selected KPI and time window")
        progress.write("2 of 4 · Building segment costs")
        for model in models:
            progress.write(f"3 of 4 · Scanning {friendly[model].lower()} break counts")
            scan, segments, fitted, breaks = dynamic_programming_scan(dates, y, model, int(min_segment))
            scan_parts.append(scan)
            segment_parts.append(segments)
            fit_by_model[model] = fitted
            breaks_by_model[model] = breaks
        scan_df = pd.concat(scan_parts, ignore_index=True)
        segment_df = pd.concat(segment_parts, ignore_index=True)
        progress.write("4 of 4 · Creating charts, notes, and downloads")
        chart_png, bic_png = make_analysis_chart(analysis_data, fit_by_model, breaks_by_model, scan_df)
    except Exception as exc:
        progress.update(label="Analysis could not be completed", state="error", expanded=True)
        st.error(f"The analysis stopped before producing outputs: {exc}")
        st.stop()

    config = {
        "file_name": file_obj.name,
        "sheet": sheet_name,
        "date_column": date_column,
        "kpi_column": kpi_column,
        "window_start": str(window_start),
        "window_end": str(window_end),
        "window_choice": window_choice,
        "aggregation": aggregation,
        "method_choice": method_choice,
        "min_segment": int(min_segment),
        "series": analysis_data,
    }
    notes = build_notes(config, details, scan_df, segment_df, warnings)
    zip_bytes = create_zip(scan_df, segment_df, chart_png, bic_png, notes, config)
    st.session_state.analysis_result = {
        "analysis_key": current_config_key,
        "scan": scan_df,
        "segments": segment_df,
        "chart_png": chart_png,
        "bic_png": bic_png,
        "notes": notes,
        "warnings": warnings,
        "zip": zip_bytes,
        "config": {key: value for key, value in config.items() if key != "series"},
        "data": analysis_data,
        "fits": fit_by_model,
        "breaks": breaks_by_model,
        "details": details,
    }
    progress.update(label="Analysis complete", state="complete", expanded=False)

result = st.session_state.analysis_result
if result is not None and result.get("analysis_key") != current_config_key:
    result = None
if result is not None:
    st.markdown("---")
    stepbar(4)
    st.markdown("## Analysis results")
    conf = result["config"]
    st.caption(f"{conf['kpi_column']} · {conf['sheet']} · {conf['window_start']} to {conf['window_end']} · {conf['aggregation']}")

    selected_models = result["scan"][result["scan"]["selected_by_bic"]]
    metric_cols = st.columns(max(1, len(selected_models)))
    for position, (_, row) in enumerate(selected_models.iterrows()):
        model_label = row["model"].replace("_", " ").title()
        break_text = f"{int(row['break_count'])} break(s)"
        metric_cols[position].metric(f"{model_label} · selected by BIC", break_text, f"BIC {row['bic']:.2f}")

    tabs = st.tabs(["Overview", "Break-count scan", "Regime segments", "Notes and warnings"])
    with tabs[0]:
        st.markdown("### KPI history and estimated regimes")
        st.image(result["chart_png"], use_container_width=True)
        st.markdown("### BIC across candidate break counts")
        st.image(result["bic_png"], use_container_width=True)
    with tabs[1]:
        st.markdown("### Candidate segmentations")
        st.caption("Lower BIC is preferred within each model. A highlighted row is the selected break count for that model.")
        st.dataframe(
            result["scan"].sort_values(["model", "break_count"]).reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )
    with tabs[2]:
        st.markdown("### BIC-selected regimes")
        st.dataframe(result["segments"], use_container_width=True, hide_index=True)
    with tabs[3]:
        st.markdown("### Method justification")
        st.write("The app compares piecewise level and/or trend descriptions. For each feasible regime count, dynamic programming finds the minimum-SSE partition, then BIC selects a count. Breaks are estimated boundaries for investigation; they are not causal findings or significance tests.")
        st.markdown("### Data and interpretation warnings")
        for warning in result["warnings"]:
            st.warning(warning)

    render_downloads(result)
    with st.expander("Run configuration", expanded=False):
        st.json(result["config"])
    if st.button("Next window · change dates or settings", key="next_window"):
        st.session_state.analysis_result = None
        st.rerun()
    st.caption("Next window clears the current result view but keeps the uploaded file, so you can adjust the date window and run again.")
