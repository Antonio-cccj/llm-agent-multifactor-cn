-- =============================================================================
-- Database schema for llm-agent-multifactor-cn
-- Compatible with SQLite (default) and PostgreSQL.
-- =============================================================================

CREATE TABLE IF NOT EXISTS stocks (
    ts_code      VARCHAR(12) PRIMARY KEY,
    name         VARCHAR(64) NOT NULL,
    industry     VARCHAR(64),
    market       VARCHAR(16),
    list_date    DATE,
    delist_date  DATE
);
CREATE INDEX IF NOT EXISTS idx_stocks_industry ON stocks(industry);

-- Daily OHLCV; same columns as project 1 so the data layer is reusable.
CREATE TABLE IF NOT EXISTS ohlcv_daily (
    ts_code      VARCHAR(12) NOT NULL,
    trade_date   DATE        NOT NULL,
    open         REAL,
    high         REAL,
    low          REAL,
    close        REAL,
    volume       REAL,
    amount       REAL,
    adj_factor   REAL DEFAULT 1.0,
    circ_mv      REAL,
    pe_ttm       REAL,
    pb           REAL,
    turnover     REAL,
    PRIMARY KEY (ts_code, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_ohlcv_date ON ohlcv_daily(trade_date);
CREATE INDEX IF NOT EXISTS idx_ohlcv_code_date ON ohlcv_daily(ts_code, trade_date);

-- Broker research reports used to derive the LLM text factor.
CREATE TABLE IF NOT EXISTS research_reports (
    report_id    VARCHAR(64) PRIMARY KEY,
    ts_code      VARCHAR(12) NOT NULL,
    report_date  DATE        NOT NULL,
    broker       VARCHAR(64),
    title        VARCHAR(512),
    summary      TEXT,
    rating       VARCHAR(32),               -- 买入/增持/中性/减持/卖出
    target_price REAL,
    source       VARCHAR(32),
    fetched_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_reports_code_date ON research_reports(ts_code, report_date);

-- Output of factors/text_llm/sentiment_factor.py - one row per stock per day.
CREATE TABLE IF NOT EXISTS llm_factor (
    ts_code     VARCHAR(12) NOT NULL,
    trade_date  DATE        NOT NULL,
    sentiment   REAL,                       -- in [-1, 1]
    earn_expect REAL,                       -- normalised earnings-expectation change
    target_pr   REAL,                       -- normalised target-price upside
    blended     REAL,                       -- combined LLM factor
    n_reports   INTEGER,
    PRIMARY KEY (ts_code, trade_date)
);

-- Tall (long-format) factor panel: one row per (date, code, factor).  Wide
-- materialisations live in memory.
CREATE TABLE IF NOT EXISTS factor_panel (
    factor_name VARCHAR(64) NOT NULL,
    ts_code     VARCHAR(12) NOT NULL,
    trade_date  DATE        NOT NULL,
    value       REAL,
    PRIMARY KEY (factor_name, ts_code, trade_date)
);
CREATE INDEX IF NOT EXISTS idx_factor_date ON factor_panel(trade_date);

-- Backtest run history; small enough to keep all runs.
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id      VARCHAR(64) PRIMARY KEY,
    started_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    config_json TEXT,
    ic_mean     REAL,
    ic_ir       REAL,
    sharpe      REAL,
    cagr        REAL,
    max_dd      REAL,
    notes       TEXT
);
