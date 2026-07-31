"""Data ingestion: loads raw files, schema checks, dtype casting."""

import logging
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration from *config_path*."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def ingest_lending_club(
    raw_dir: Path, interim_dir: Path, config: dict
) -> pd.DataFrame:
    """Load and validate Lending Club data.

    Reads the first file matching the configured glob pattern, validates
    column presence and row-count bounds, parses date strings and
    percentage columns, and writes a Parquet copy to the interim
    directory.
    """
    lc_cfg = config["ingestion"]["lending_club"]
    file_pattern = lc_cfg["file_pattern"]
    files = list(raw_dir.glob(file_pattern))
    if not files:
        raise FileNotFoundError(f"No files matching '{file_pattern}' in {raw_dir}")

    filepath = files[0]
    if len(files) > 1:
        logger.warning("Multiple files match '%s'; using %s", file_pattern, filepath)

    logger.info("Loading Lending Club data from %s", filepath)
    df = pd.read_csv(filepath, compression="gzip", low_memory=False)
    logger.info("Loaded %s rows with %s columns", f"{len(df):,}", len(df.columns))

    # ---- schema check ----------------------------------------------------
    expected = set(lc_cfg["expected_columns"])
    actual = set(df.columns)
    missing = expected - actual
    if missing:
        logger.warning("Missing expected columns: %s", missing)

    extras = actual - expected
    if extras:
        logger.info("Extra columns not in schema (ignored): %s", extras)

    # ---- row count validation --------------------------------------------
    row_min = lc_cfg["row_count_min"]
    row_max = lc_cfg["row_count_max"]
    if not (row_min <= len(df) <= row_max):
        logger.warning(
            "Row count %s outside expected range [%s, %s]",
            f"{len(df):,}",
            f"{row_min:,}",
            f"{row_max:,}",
        )

    # ---- parse date columns ----------------------------------------------
    date_columns = ["issue_d", "earliest_cr_line", "last_pymnt_d", "last_credit_pull_d"]
    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="%b-%Y", errors="coerce")
            n_null = df[col].isna().sum()
            if n_null > 0:
                logger.warning("Column '%s' — %s nulls after date parse", col, n_null)

    # ---- percentage strings → float --------------------------------------
    pct_columns = ["int_rate", "revol_util"]
    for col in pct_columns:
        if col in df.columns and df[col].dtype == object:
            df[col] = (
                df[col]
                .str.replace("%", "", regex=False)
                .astype(float)
                .div(100.0)
            )
            logger.info("Column '%s' converted from percentage string to float", col)

    # ---- write to interim ------------------------------------------------
    interim_dir.mkdir(parents=True, exist_ok=True)
    interim_path = interim_dir / "lending_club_ingested.parquet"
    df.to_parquet(interim_path, index=False)
    logger.info("Wrote ingested data to %s", interim_path)

    return df


def ingest_home_credit(
    raw_dir: Path, interim_dir: Path, config: dict
) -> dict[str, pd.DataFrame]:
    """Load all Home Credit CSV tables and persist them as Parquet.

    Returns a dictionary mapping table names to DataFrames.
    """
    hc_config = config["ingestion"]["home_credit"]
    tables: dict[str, pd.DataFrame] = {}

    for key, filename in hc_config.items():
        filepath = raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Required Home Credit file not found: {filepath}")
        logger.info("Loading Home Credit table '%s' from %s", key, filepath)
        tables[key] = pd.read_csv(filepath)
        logger.info("  -> %s rows", f"{len(tables[key]):,}")

    # Write each table to interim
    interim_dir.mkdir(parents=True, exist_ok=True)
    for key, df in tables.items():
        path = interim_dir / f"home_credit_{key}.parquet"
        df.to_parquet(path, index=False)

    logger.info("All Home Credit tables ingested and written to interim")
    return tables


def ingest_data(
    config_path: str,
    dataset: str | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Main ingestion entry point.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    dataset : str or None
        One of ``"lending_club"`` or ``"home_credit"``.  Falls back to the
        ``dataset`` key in the config file.

    Returns
    -------
    pd.DataFrame or dict[str, pd.DataFrame]
        Lending Club returns a single DataFrame; Home Credit returns a
        dictionary of table-name → DataFrame.
    """
    config = load_config(config_path)

    if dataset is None:
        dataset = config.get("dataset", "lending_club")

    raw_dir = Path(config["paths"]["data_raw"])
    interim_dir = Path(config["paths"]["data_interim"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "lending_club":
        return ingest_lending_club(raw_dir, interim_dir, config)
    elif dataset == "home_credit":
        return ingest_home_credit(raw_dir, interim_dir, config)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
