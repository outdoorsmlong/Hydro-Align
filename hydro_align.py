#!/usr/bin/env python3
"""
hydro_align.py - Align hydrologic time-series variables to a constant time interval.

Reads rainfall, stream stage, water surface elevation (WSE), depth, or any other
time-series variables from one or more spreadsheets (.xlsx, .xls, .csv) and
resamples everything onto a single, uniform time step.

Key concept
-----------
Variables are handled differently based on their physical meaning:

  * ACCUMULATED variables (rainfall, precip): summed over each interval when
    downsampling; distributed as zero-fill (not interpolated!) when upsampling.
  * INSTANTANEOUS variables (stage, WSE, depth, flow, temperature): linearly
    interpolated in time onto the target timestamps (or interval-averaged
    with --instant-method mean).

Usage examples
--------------
  # Single file, 15-minute interval, auto-detect variable types:
  python hydro_align.py gauge_data.xlsx -i 15min -o aligned.xlsx

  # Multiple files merged onto one 1-hour axis:
  python hydro_align.py rain.csv stage.xlsx wse.xlsx -i 1H -o aligned.csv

  # Read every sheet of a workbook:
  python hydro_align.py logger.xlsx --all-sheets -i 5min -o out.xlsx

  # Force a column to be treated as rainfall (accumulated):
  python hydro_align.py data.csv -i 30min --rain-cols "Tipping_Bucket" -o out.csv

Interval strings follow pandas offset aliases: 5min, 15min, 1H, 6H, 1D, etc.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Variable classification
# ----------------------------------------------------------------------------

# Column-name patterns that indicate an ACCUMULATED (sum-type) variable
RAIN_PATTERNS = [
    r"rain", r"precip", r"ppt", r"rf\b", r"tips?\b", r"bucket",
]

# Column-name patterns that indicate an INSTANTANEOUS (state-type) variable
INSTANT_PATTERNS = [
    r"stage", r"wse", r"water\s*surface", r"elev", r"depth", r"level",
    r"gage\s*height", r"gauge\s*height", r"flow", r"discharge", r"cfs",
    r"velocity", r"temp", r"cond", r"turb", r"ph\b", r"do\b", r"head",
]

DATETIME_PATTERNS = [
    r"date.?time", r"timestamp", r"^date$", r"^time$", r"reading\s*time",
    r"sample\s*time", r"datetime",
]


def classify_column(name: str, rain_override=None, instant_override=None) -> str:
    """Return 'rain', 'instant', or 'unknown' for a column name."""
    if rain_override and name in rain_override:
        return "rain"
    if instant_override and name in instant_override:
        return "instant"
    low = name.lower()
    for pat in RAIN_PATTERNS:
        if re.search(pat, low):
            return "rain"
    for pat in INSTANT_PATTERNS:
        if re.search(pat, low):
            return "instant"
    return "unknown"


def find_datetime_column(df: pd.DataFrame, explicit=None):
    """Locate the datetime column: explicit name > name pattern > first parseable column."""
    if explicit:
        if explicit in df.columns:
            return explicit
        raise ValueError(f"Datetime column '{explicit}' not found. Columns: {list(df.columns)}")

    for col in df.columns:
        low = str(col).lower().strip()
        for pat in DATETIME_PATTERNS:
            if re.search(pat, low):
                return col

    # Fall back: first column that parses as datetime for >90% of non-null rows
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            continue
        parsed = pd.to_datetime(s, errors="coerce")
        if parsed.notna().mean() > 0.9:
            return col
    raise ValueError(
        f"Could not identify a datetime column. Columns found: {list(df.columns)}. "
        "Specify one with --datetime-col."
    )


# Separate DATE + TIME column handling
def combine_date_time_cols(df: pd.DataFrame):
    """If the sheet has separate Date and Time columns, combine them."""
    cols = {str(c).lower().strip(): c for c in df.columns}
    if "date" in cols and "time" in cols:
        d, t = cols["date"], cols["time"]
        combined = pd.to_datetime(
            df[d].astype(str).str.strip() + " " + df[t].astype(str).str.strip(),
            errors="coerce",
        )
        if combined.notna().mean() > 0.9:
            df = df.drop(columns=[d, t])
            df.insert(0, "DateTime", combined)
            return df, "DateTime"
    return df, None


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

def read_one_table(path: Path, sheet=None, datetime_col=None, header_row=0):
    """Read a single table (one CSV, or one sheet of a workbook) into a tidy frame
    indexed by datetime with numeric data columns."""
    if path.suffix.lower() in (".csv", ".txt", ".tsv"):
        sep = "\t" if path.suffix.lower() == ".tsv" else None
        df = pd.read_csv(path, sep=sep, engine="python", header=header_row)
        label = path.stem
    else:
        df = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0,
                           header=header_row)
        label = f"{path.stem}" + (f"[{sheet}]" if sheet not in (None, 0) else "")

    df.columns = [str(c).strip() for c in df.columns]

    # Handle separate Date + Time columns
    df, combined_col = combine_date_time_cols(df)
    dt_col = combined_col or find_datetime_column(df, explicit=datetime_col)

    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    n_bad = df[dt_col].isna().sum()
    if n_bad:
        print(f"  [warn] {label}: dropped {n_bad} rows with unparseable timestamps")
    df = df.dropna(subset=[dt_col]).sort_values(dt_col)
    df = df.drop_duplicates(subset=[dt_col], keep="first").set_index(dt_col)

    # Keep only columns that are mostly numeric
    keep = {}
    for col in df.columns:
        num = pd.to_numeric(df[col], errors="coerce")
        if num.notna().mean() >= 0.5:  # at least half numeric
            keep[col] = num
    if not keep:
        raise ValueError(f"{label}: no numeric data columns found.")
    out = pd.DataFrame(keep, index=df.index)
    out.attrs["label"] = label
    return out


def gather_tables(paths, all_sheets=False, sheets=None, datetime_col=None, header_row=0):
    """Read all requested files/sheets. Returns list of DataFrames."""
    tables = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            sys.exit(f"ERROR: file not found: {path}")
        if path.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
            if all_sheets:
                xl = pd.ExcelFile(path)
                use = xl.sheet_names
            elif sheets:
                use = sheets
            else:
                use = [0]
            for sh in use:
                try:
                    tables.append(read_one_table(path, sheet=sh,
                                                 datetime_col=datetime_col,
                                                 header_row=header_row))
                except ValueError as e:
                    print(f"  [skip] {path.name} sheet '{sh}': {e}")
        else:
            tables.append(read_one_table(path, datetime_col=datetime_col,
                                          header_row=header_row))
    if not tables:
        sys.exit("ERROR: no usable data tables were found.")
    return tables


# ----------------------------------------------------------------------------
# Alignment
# ----------------------------------------------------------------------------

def native_step(index: pd.DatetimeIndex):
    """Median native time step of a series, as a Timedelta."""
    if len(index) < 2:
        return None
    return pd.Series(index).diff().median()


def align_series(s: pd.Series, target: pd.DatetimeIndex, interval: pd.Timedelta,
                 kind: str, instant_method: str, max_gap: pd.Timedelta | None):
    """Resample one series onto the target index according to its type."""
    s = s.dropna()
    if s.empty:
        return pd.Series(np.nan, index=target)

    step = native_step(s.index)

    if kind == "rain":
        # Rainfall: each target timestamp holds the total accumulated in the
        # interval ENDING at that timestamp (standard convention for rain gauges).
        binned = s.resample(interval, label="right", closed="right",
                            origin=target[0] - interval).sum(min_count=1)
        out = binned.reindex(target)
        # Upsampling accumulated data (native step > target): totals can't be
        # split without assumptions, so intervals inside a native step get 0
        # and the full native total lands on its recorded timestamp's bin.
        # NaN outside the record period is preserved.
        rec_start, rec_end = s.index.min(), s.index.max()
        inside = (target > rec_start - interval) & (target <= rec_end + (step or interval))
        out[inside] = out[inside].fillna(0.0)
        return out

    # Instantaneous variables
    if instant_method == "mean" and step is not None and step <= interval:
        # Downsampling: interval-average, stamped at interval end
        binned = s.resample(interval, label="right", closed="right",
                            origin=target[0] - interval).mean()
        out = binned.reindex(target)
    else:
        # Interpolate onto the exact target timestamps
        union = s.index.union(target)
        interp = s.reindex(union).interpolate(method="time",
                                              limit_direction="both")
        out = interp.reindex(target)

    # Never extrapolate beyond the record; mask gaps longer than max_gap
    out[(target < s.index.min()) | (target > s.index.max())] = np.nan
    if max_gap is not None and len(s) > 1:
        gap_starts = s.index[:-1]
        gap_ends = s.index[1:]
        gaps = gap_ends - gap_starts
        for g0, g1 in zip(gap_starts[gaps > max_gap], gap_ends[gaps > max_gap]):
            out[(target > g0) & (target < g1)] = np.nan
    return out


def align_all(tables, interval_str, instant_method="interpolate",
              rain_cols=None, instant_cols=None, max_gap=None,
              start=None, end=None):
    interval = pd.Timedelta(pd.tseries.frequencies.to_offset(interval_str))

    t0 = min(t.index.min() for t in tables)
    t1 = max(t.index.max() for t in tables)
    if start:
        t0 = pd.to_datetime(start)
    if end:
        t1 = pd.to_datetime(end)
    t0 = t0.floor(interval_str)
    t1 = t1.ceil(interval_str)
    target = pd.date_range(t0, t1, freq=interval_str)

    max_gap_td = pd.Timedelta(max_gap) if max_gap else None

    result = pd.DataFrame(index=target)
    result.index.name = "DateTime"
    report = []

    seen = {}
    for tbl in tables:
        label = tbl.attrs.get("label", "table")
        for col in tbl.columns:
            kind = classify_column(col, rain_cols, instant_cols)
            eff_kind = kind if kind != "unknown" else "instant"
            out_name = col
            if out_name in seen:
                out_name = f"{col} ({label})"
            seen[out_name] = True

            step = native_step(tbl.index)
            aligned = align_series(tbl[col], target, interval, eff_kind,
                                   instant_method, max_gap_td)
            result[out_name] = aligned
            report.append({
                "Column": out_name,
                "Source": label,
                "Detected type": kind,
                "Method": ("sum (accumulate)" if eff_kind == "rain"
                           else instant_method),
                "Native step": str(step) if step is not None else "n/a",
                "Records in": int(tbl[col].notna().sum()),
                "Records out": int(aligned.notna().sum()),
                "First": str(tbl[col].dropna().index.min()),
                "Last": str(tbl[col].dropna().index.max()),
            })
            if kind == "unknown":
                print(f"  [note] '{col}': type not recognized from name -> "
                      f"treated as instantaneous ({instant_method}). "
                      f"Use --rain-cols to override if this is accumulated data.")
    return result, pd.DataFrame(report), interval


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

def write_output(result, report, out_path):
    out = Path(out_path)
    if out.suffix.lower() == ".csv":
        result.to_csv(out, float_format="%.4f")
        report_path = out.with_name(out.stem + "_report.csv")
        report.to_csv(report_path, index=False)
        return [out, report_path]
    with pd.ExcelWriter(out, engine="openpyxl", datetime_format="yyyy-mm-dd hh:mm") as xw:
        result.to_excel(xw, sheet_name="Aligned Data", float_format="%.4f")
        report.to_excel(xw, sheet_name="Alignment Report", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2" if ws.title == "Aligned Data" else "A2"
            for i, col_cells in enumerate(ws.columns, start=1):
                width = max((len(str(c.value)) for c in col_cells if c.value is not None),
                            default=10)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(width + 2, 12), 40)
    return [out]


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Align hydrologic time series (rainfall, stage, WSE, depth, ...) "
                    "from one or more spreadsheets to a constant time interval.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage examples")[1] if "Usage examples" in __doc__ else "")
    ap.add_argument("files", nargs="+", help="Input files (.xlsx, .xls, .csv, .tsv)")
    ap.add_argument("-i", "--interval", required=True,
                    help="Target interval (pandas offset alias): 5min, 15min, 1H, 1D ...")
    ap.add_argument("-o", "--output", default="aligned_output.xlsx",
                    help="Output file (.xlsx or .csv). Default: aligned_output.xlsx")
    ap.add_argument("--all-sheets", action="store_true",
                    help="Read every sheet of each Excel workbook")
    ap.add_argument("--sheets", nargs="+", default=None,
                    help="Specific sheet names to read from each workbook")
    ap.add_argument("--datetime-col", default=None,
                    help="Name of the datetime column (auto-detected if omitted)")
    ap.add_argument("--header-row", type=int, default=0,
                    help="0-based row number of the header (default 0)")
    ap.add_argument("--instant-method", choices=["interpolate", "mean"],
                    default="interpolate",
                    help="How to align instantaneous variables (default: interpolate)")
    ap.add_argument("--rain-cols", nargs="+", default=None,
                    help="Column names to force-treat as accumulated rainfall")
    ap.add_argument("--instant-cols", nargs="+", default=None,
                    help="Column names to force-treat as instantaneous")
    ap.add_argument("--max-gap", default=None,
                    help="Do not interpolate across data gaps longer than this "
                         "(e.g. '2H', '1D'). Default: interpolate all gaps")
    ap.add_argument("--start", default=None, help="Clip output start (e.g. '2025-01-01')")
    ap.add_argument("--end", default=None, help="Clip output end")
    args = ap.parse_args()

    print(f"Reading {len(args.files)} file(s)...")
    tables = gather_tables(args.files, all_sheets=args.all_sheets,
                           sheets=args.sheets, datetime_col=args.datetime_col,
                           header_row=args.header_row)
    for t in tables:
        print(f"  loaded: {t.attrs['label']}  ({len(t)} rows, "
              f"{len(t.columns)} variable(s): {', '.join(t.columns)})")

    print(f"\nAligning to {args.interval} interval...")
    result, report, interval = align_all(
        tables, args.interval, instant_method=args.instant_method,
        rain_cols=args.rain_cols, instant_cols=args.instant_cols,
        max_gap=args.max_gap, start=args.start, end=args.end)

    print(f"\nOutput axis: {result.index[0]}  ->  {result.index[-1]}  "
          f"({len(result)} timestamps @ {args.interval})")
    print(report.to_string(index=False))

    written = write_output(result, report, args.output)
    print("\nWrote:")
    for w in written:
        print(f"  {w}")


if __name__ == "__main__":
    main()
