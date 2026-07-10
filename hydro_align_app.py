"""
Hydro Align - Streamlit app
---------------------------
Web interface for aligning hydrologic time series (rainfall, stream stage,
water surface elevation, depth, ...) from one or more spreadsheets onto a
constant, user-selected time interval.

Run with:
    streamlit run hydro_align_app.py

Requires hydro_align.py in the same folder (the alignment engine), plus:
    pip install streamlit pandas openpyxl xlrd
"""

import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

# Reuse the tested engine from the CLI tool
from hydro_align import (
    align_series,
    classify_column,
    combine_date_time_cols,
    find_datetime_column,
    native_step,
)

st.set_page_config(page_title="Hydro Align", page_icon="💧", layout="wide")

st.title("💧 Hydro Align")
st.caption(
    "Align rainfall, stream stage, water surface elevation, depth, and other "
    "time-series variables from one or more spreadsheets to a constant time interval. "
    "Rainfall is **accumulated (summed)**; instantaneous variables are "
    "**interpolated or interval-averaged**."
)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def read_uploaded_table(df: pd.DataFrame, label: str) -> pd.DataFrame | None:
    """Tidy a raw frame: datetime index + numeric columns. Returns None if unusable."""
    df.columns = [str(c).strip() for c in df.columns]
    df, combined = combine_date_time_cols(df)
    try:
        dt_col = combined or find_datetime_column(df)
    except ValueError:
        st.warning(f"**{label}**: no datetime column found — skipped.")
        return None
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    n_bad = int(df[dt_col].isna().sum())
    if n_bad:
        st.info(f"**{label}**: dropped {n_bad} rows with unreadable timestamps.")
    df = (df.dropna(subset=[dt_col])
            .sort_values(dt_col)
            .drop_duplicates(subset=[dt_col], keep="first")
            .set_index(dt_col))
    keep = {}
    for col in df.columns:
        num = pd.to_numeric(df[col], errors="coerce")
        if num.notna().mean() >= 0.5:
            keep[col] = num
    if not keep:
        st.warning(f"**{label}**: no numeric data columns found — skipped.")
        return None
    out = pd.DataFrame(keep, index=df.index)
    out.attrs["label"] = label
    return out


@st.cache_data(show_spinner=False)
def load_files(uploaded, read_all_sheets: bool):
    """Read all uploaded files into (label, DataFrame-as-records) pieces.
    Cached on file bytes so re-runs are instant."""
    tables = []
    for uf in uploaded:
        name = uf.name
        data = uf.getvalue()
        if name.lower().endswith((".csv", ".txt", ".tsv")):
            sep = "\t" if name.lower().endswith(".tsv") else None
            raw = pd.read_csv(io.BytesIO(data), sep=sep, engine="python")
            tables.append((name.rsplit(".", 1)[0], raw))
        else:
            xl = pd.ExcelFile(io.BytesIO(data))
            sheets = xl.sheet_names if read_all_sheets else xl.sheet_names[:1]
            for sh in sheets:
                raw = xl.parse(sh)
                lbl = name.rsplit(".", 1)[0]
                if len(xl.sheet_names) > 1:
                    lbl += f" [{sh}]"
                tables.append((lbl, raw))
    return tables


def to_excel_bytes(result: pd.DataFrame, report: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl",
                        datetime_format="yyyy-mm-dd hh:mm") as xw:
        result.to_excel(xw, sheet_name="Aligned Data", float_format="%.4f")
        report.to_excel(xw, sheet_name="Alignment Report", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2" if ws.title == "Aligned Data" else "A2"
            for col_cells in ws.columns:
                width = max((len(str(c.value)) for c in col_cells
                             if c.value is not None), default=10)
                ws.column_dimensions[col_cells[0].column_letter].width = \
                    min(max(width + 2, 12), 40)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Sidebar - settings
# ----------------------------------------------------------------------------

with st.sidebar:
    st.header("1 · Upload data")
    uploaded = st.file_uploader(
        "Spreadsheets (.xlsx, .xls, .csv, .tsv)",
        type=["xlsx", "xls", "xlsm", "csv", "txt", "tsv"],
        accept_multiple_files=True,
    )
    read_all_sheets = st.checkbox("Read all sheets of each workbook", value=True)

    st.header("2 · Target interval")
    presets = {
        "1 minute": "1min", "5 minutes": "5min", "6 minutes": "6min",
        "15 minutes": "15min", "30 minutes": "30min", "1 hour": "1h",
        "6 hours": "6h", "12 hours": "12h", "1 day": "1D",
        "Custom…": None,
    }
    choice = st.selectbox("Interval", list(presets.keys()), index=3)
    if presets[choice] is None:
        interval_str = st.text_input(
            "Custom interval (pandas alias, e.g. 10min, 2h, 3D)", value="10min")
    else:
        interval_str = presets[choice]

    st.header("3 · Options")
    instant_method = st.radio(
        "Instantaneous variables (stage / WSE / depth)",
        ["interpolate", "mean"],
        help="**interpolate** = value at each exact timestamp (linear in time). "
             "**mean** = average of all readings within each interval "
             "(only applies when downsampling).",
    )
    use_max_gap = st.checkbox("Don't interpolate across long data gaps", value=True)
    max_gap = st.text_input("Maximum gap (e.g. 2h, 1D)", value="6h",
                            disabled=not use_max_gap)
    clip = st.checkbox("Clip output to a date range")
    c1, c2 = st.columns(2)
    start = c1.date_input("Start", value=None, disabled=not clip)
    end = c2.date_input("End", value=None, disabled=not clip)

# ----------------------------------------------------------------------------
# Main panel
# ----------------------------------------------------------------------------

if not uploaded:
    st.info("⬅️ Upload one or more spreadsheets in the sidebar to begin. "
            "Each file/sheet needs a date-time column (or separate Date and Time "
            "columns) plus one or more numeric data columns.")
    st.stop()

raw_tables = load_files(uploaded, read_all_sheets)
tables = []
for label, raw in raw_tables:
    t = read_uploaded_table(raw.copy(), label)
    if t is not None:
        tables.append(t)

if not tables:
    st.error("No usable data tables were found in the uploaded files.")
    st.stop()

# --- Variable classification review -----------------------------------------
st.subheader("Variables found")
st.caption("Review how each column will be treated. Change any that were "
           "auto-classified incorrectly.")

var_rows = []
for tbl in tables:
    for col in tbl.columns:
        var_rows.append({
            "table": tbl.attrs["label"],
            "column": col,
            "auto": classify_column(col),
            "step": native_step(tbl.index),
            "n": int(tbl[col].notna().sum()),
        })

kind_choice = {}
include = {}
cols_ui = st.columns(min(3, max(1, len(var_rows))))
for i, row in enumerate(var_rows):
    key = (row["table"], row["column"])
    with cols_ui[i % len(cols_ui)]:
        with st.container(border=True):
            st.markdown(f"**{row['column']}**")
            st.caption(f"{row['table']} · {row['n']} records · "
                       f"native step {row['step']}")
            default = 0 if row["auto"] == "rain" else 1
            kind_choice[key] = st.selectbox(
                "Treat as", ["rain (accumulate/sum)", "instantaneous"],
                index=default, key=f"kind_{i}",
                label_visibility="collapsed")
            include[key] = st.checkbox("Include", value=True, key=f"inc_{i}")

# --- Run ---------------------------------------------------------------------
if st.button("Align data", type="primary", use_container_width=True):
    try:
        interval = pd.Timedelta(pd.tseries.frequencies.to_offset(interval_str))
    except Exception:
        st.error(f"'{interval_str}' is not a valid interval. "
                 "Try formats like 15min, 1h, 1D.")
        st.stop()

    t0 = min(t.index.min() for t in tables)
    t1 = max(t.index.max() for t in tables)
    if clip and start:
        t0 = pd.Timestamp(start)
    if clip and end:
        t1 = pd.Timestamp(end) + pd.Timedelta("1D")
    target = pd.date_range(t0.floor(interval_str), t1.ceil(interval_str),
                           freq=interval_str)
    max_gap_td = pd.Timedelta(max_gap) if use_max_gap else None

    result = pd.DataFrame(index=target)
    result.index.name = "DateTime"
    report = []
    seen = set()

    prog = st.progress(0.0, "Aligning…")
    active = [(tbl, col) for tbl in tables for col in tbl.columns
              if include[(tbl.attrs["label"], col)]]
    for j, (tbl, col) in enumerate(active):
        label = tbl.attrs["label"]
        kind = ("rain" if kind_choice[(label, col)].startswith("rain")
                else "instant")
        out_name = col if col not in seen else f"{col} ({label})"
        seen.add(out_name)
        aligned = align_series(tbl[col], target, interval, kind,
                               instant_method, max_gap_td)
        result[out_name] = aligned
        report.append({
            "Column": out_name, "Source": label,
            "Type": "rainfall (sum)" if kind == "rain" else f"instantaneous ({instant_method})",
            "Native step": str(native_step(tbl.index)),
            "Records in": int(tbl[col].notna().sum()),
            "Records out": int(aligned.notna().sum()),
        })
        prog.progress((j + 1) / len(active))
    prog.empty()
    report = pd.DataFrame(report)

    st.session_state["result"] = result
    st.session_state["report"] = report
    st.session_state["interval_str"] = interval_str

# --- Results -----------------------------------------------------------------
if "result" in st.session_state:
    result = st.session_state["result"]
    report = st.session_state["report"]
    ivl = st.session_state["interval_str"]

    st.success(f"Aligned {len(report)} variable(s) to a **{ivl}** interval — "
               f"{len(result):,} timestamps from {result.index[0]} to "
               f"{result.index[-1]}.")

    tab_plot, tab_data, tab_report = st.tabs(["📈 Plot", "🗂 Data", "📋 Report"])

    with tab_plot:
        rain_cols = [r["Column"] for _, r in report.iterrows()
                     if r["Type"].startswith("rainfall")]
        inst_cols = [c for c in result.columns if c not in rain_cols]
        if rain_cols:
            st.markdown("**Rainfall (per interval)**")
            st.bar_chart(result[rain_cols], height=200)
        if inst_cols:
            st.markdown("**Instantaneous variables**")
            sel = st.multiselect("Show", inst_cols, default=inst_cols)
            if sel:
                st.line_chart(result[sel], height=320)

    with tab_data:
        st.dataframe(result, use_container_width=True, height=420)

    with tab_report:
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.caption("Rainfall totals are conserved when resampling. "
                   "Instantaneous variables are never extrapolated beyond "
                   "their period of record, and gaps longer than the maximum "
                   "gap setting are left blank rather than interpolated.")

    stamp = datetime.now().strftime("%Y%m%d")
    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download Excel (.xlsx)",
        data=to_excel_bytes(result, report),
        file_name=f"aligned_{ivl}_{stamp}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Download CSV",
        data=result.to_csv(float_format="%.4f").encode(),
        file_name=f"aligned_{ivl}_{stamp}.csv",
        mime="text/csv",
        use_container_width=True,
    )
