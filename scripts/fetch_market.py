
import json
import pathlib
import re
import time
from datetime import datetime, timezone

import requests
import yfinance as yf
import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

KAP_URL = "https://www.kap.org.tr/tr/api/company/items/IGS/A"
HEADERS = {"User-Agent": "Mozilla/5.0"}

BATCH_SIZE = 20
SLEEP_SECONDS = 2
HISTORY_DAYS = 260


def get_universe():
    response = requests.get(
        KAP_URL,
        headers=HEADERS,
        timeout=30
    )
    response.raise_for_status()

    companies = response.json()
    symbols = {}

    for company in companies:
        if not isinstance(company, dict):
            continue

        code = str(
            company.get("stockCode") or ""
        ).strip().upper()

        name = str(
            company.get("kapMemberTitle") or ""
        ).strip()

        if re.fullmatch(r"[A-Z0-9]{3,6}", code):
            if name:
                symbols[code] = name

    if not symbols:
        raise RuntimeError(
            "KAP şirket listesi alınamadı."
        )

    return dict(sorted(symbols.items()))


def safe_number(value, digits=4):
    try:
        number = float(value)

        if pd.isna(number):
            return None

        return round(number, digits)

    except (TypeError, ValueError):
        return None


def calculate_indicators(close):
    close = close.dropna().astype(float)

    if len(close) < 2:
        return {}

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain == 0),
        50
    )

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    macd = ema12 - ema26

    macd_signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    macd_histogram = macd - macd_signal

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    ema20 = close.ewm(
        span=20,
        adjust=False
    ).mean()

    ema50 = close.ewm(
        span=50,
        adjust=False
    ).mean()

    std20 = close.rolling(20).std()

    upper_band = sma20 + (2 * std20)
    lower_band = sma20 - (2 * std20)

    return {
        "rsi14": safe_number(rsi.iloc[-1], 2),
        "macd": safe_number(macd.iloc[-1], 4),
        "macd_signal": safe_number(
            macd_signal.iloc[-1], 4
        ),
        "macd_histogram": safe_number(
            macd_histogram.iloc[-1], 4
        ),
        "sma20": safe_number(sma20.iloc[-1]),
        "sma50": safe_number(sma50.iloc[-1]),
        "sma200": safe_number(sma200.iloc[-1]),
        "ema20": safe_number(ema20.iloc[-1]),
        "ema50": safe_number(ema50.iloc[-1]),
        "bollinger_upper": safe_number(
            upper_band.iloc[-1]
        ),
        "bollinger_middle": safe_number(
            sma20.iloc[-1]
        ),
        "bollinger_lower": safe_number(
            lower_band.iloc[-1]
        )
    }


def calculate_atr(df, period=14):
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    return safe_number(atr.iloc[-1])


def calculate_adx(df, period=14):
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0),
        0.0
    )

    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0),
        0.0
    )

    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    plus_di = 100 * (
        plus_dm.ewm(
            alpha=1 / period,
            adjust=False
        ).mean() / atr
    )

    minus_di = 100 * (
        minus_dm.ewm(
            alpha=1 / period,
            adjust=False
        ).mean() / atr
    )

    denominator = (plus_di + minus_di).replace(
        0, float("nan")
    )

    dx = (
        (plus_di - minus_di).abs()
        / denominator
    ) * 100

    adx = dx.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    return {
        "adx14": safe_number(adx.iloc[-1], 2),
        "plus_di14": safe_number(plus_di.iloc[-1], 2),
        "minus_di14": safe_number(minus_di.iloc[-1], 2)
    }


def get_ticker_frame(prices, ticker):
    if prices is None or prices.empty:
        return None

    if not isinstance(prices.columns, pd.MultiIndex):
        return prices.copy()

    for level in range(prices.columns.nlevels):
        values = prices.columns.get_level_values(level)

        if ticker in values:
            try:
                result = prices.xs(
                    ticker,
                    axis=1,
                    level=level
                )

                if isinstance(result.columns, pd.MultiIndex):
                    result.columns = [
                        col[0] if isinstance(col, tuple) else col
                        for col in result.columns
                    ]

                return result.copy()

            except (KeyError, ValueError):
                pass

    return None


def make_history(df):
    history = []

    recent = df.tail(HISTORY_DAYS)

    for date, row in recent.iterrows():
        history.append({
            "date": str(date.date()),
            "open": safe_number(row.get("Open")),
            "high": safe_number(row.get("High")),
            "low": safe_number(row.get("Low")),
            "close": safe_number(row.get("Close")),
            "adj_close": safe_number(
                row.get("Adj Close")
            ),
            "volume": (
                int(row["Volume"])
                if pd.notna(row.get("Volume"))
                else None
            )
        })

    return history


def analyze_stock(symbol, name, df):
    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(column in df.columns for column in required):
        raise ValueError("Gerekli fiyat sütunları eksik.")

    df = df.copy()

    for column in required:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(subset=["Close"])

    if len(df) < 2:
        raise ValueError("Yeterli fiyat geçmişi yok.")

    raw_close = df["Close"].astype(float)

    # Teknik göstergelerde temettü ve bölünme
    # etkilerini azaltmak için Adj Close kullanılır.
    if (
        "Adj Close" in df.columns
        and df["Adj Close"].notna().sum() >= 2
    ):
        adjusted_close = df["Adj Close"].fillna(
            raw_close
        ).astype(float)

    else:
        adjusted_close = raw_close

    last = float(raw_close.iloc[-1])
    previous = float(raw_close.iloc[-2])

    indicators = calculate_indicators(
        adjusted_close
    )

    indicators.update(
        calculate_adx(df)
    )

    atr = calculate_atr(df)

    volume = df["Volume"].dropna()

    last_volume = (
        int(volume.iloc[-1])
        if len(volume)
        else None
    )

    average_volume = (
        safe_number(volume.tail(20).mean(), 0)
        if len(volume)
        else None
    )

    volume_ratio = None

    if average_volume and last_volume is not None:
        volume_ratio = safe_number(
            last_volume / average_volume,
            2
        )

    item = {
        "symbol": symbol,
        "name": name,

        # Güncel fiyat: ham kapanış.
        "price": safe_number(last),
        "previous_close": safe_number(previous),

        "change_pct": safe_number(
            (last / previous - 1) * 100,
            2
        ) if previous else None,

        "open": safe_number(df["Open"].iloc[-1]),
        "high": safe_number(df["High"].iloc[-1]),
        "low": safe_number(df["Low"].iloc[-1]),
        "volume": last_volume,

        "adjusted_close": safe_number(
            adjusted_close.iloc[-1]
        ),

        "average_volume20": average_volume,
        "volume_ratio20": volume_ratio,
        "atr14": atr,

        **indicators,

        "date": str(df.index[-1].date()),

        "source": "Yahoo Finance",
        "price_type": "Ham kapanış",
        "indicator_price_type": "Düzeltilmiş kapanış",
        "delay_note": (
            "Gecikmeli veri; canlı fiyat garantisi yoktur."
        ),

        "history": make_history(df)
    }

    return item


def main():
    started_at = datetime.now(timezone.utc)

    universe = get_universe()
    symbols = list(universe.keys())

    results = []
    errors = []

    print("KAP şirket listesi:", len(symbols))

    for start in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[start:start + BATCH_SIZE]

        tickers = [
            symbol + ".IS"
            for symbol in batch
        ]

        print(
            "İşleniyor:",
            start + 1,
            "-",
            start + len(batch),
            "/",
            len(symbols)
        )

        try:
            prices = yf.download(
                tickers,
                period="1y",
                interval="1d",
                auto_adjust=False,
                actions=False,
                group_by="ticker",
                progress=False,
                threads=False,
                timeout=30
            )

            for symbol in batch:
                ticker = symbol + ".IS"

                try:
                    df = get_ticker_frame(
                        prices,
                        ticker
                    )

                    if df is None or df.empty:
                        errors.append({
                            "symbol": symbol,
                            "reason": "Yahoo verisi bulunamadı."
                        })
                        continue

                    item = analyze_stock(
                        symbol,
                        universe[symbol],
                        df
                    )

                    results.append(item)

                except Exception as error:
                    errors.append({
                        "symbol": symbol,
                        "reason": str(error)[:250]
                    })

                    print(
                        "Hisse hatası:",
                        symbol,
                        str(error)
                    )

        except Exception as error:
            print("Grup hatası:", str(error))

            for symbol in batch:
                errors.append({
                    "symbol": symbol,
                    "reason": str(error)[:250]
                })

        time.sleep(SLEEP_SECONDS)

    if not results:
        raise RuntimeError(
            "Hiçbir hisse verisi alınamadı. "
            "KAP ve Yahoo Finance bağlantısını kontrol edin."
        )

    results.sort(
        key=lambda item: item["symbol"]
    )

    output = {
        "schema_version": 2,
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "started_at": started_at.isoformat(),

        "source": "KAP + Yahoo Finance",

        "universe_source": KAP_URL,

        "price_source": "Yahoo Finance",

        "price_note": (
            "Gecikmeli günlük veri. "
            "Anlık BIST fiyatı değildir."
        ),

        "universe_count": len(symbols),
        "success_count": len(results),
        "error_count": len(errors),

        "coverage_pct": round(
            len(results) / len(symbols) * 100,
            2
        ),

        "history_days": HISTORY_DAYS,

        "errors": errors,

        "data": results
    }

    market_file = DATA / "market.json"
    universe_file = DATA / "universe.json"

    market_file.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    universe_output = {
        "updated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "KAP",
        "count": len(universe),
        "symbols": universe
    }

    universe_file.write_text(
        json.dumps(
            universe_output,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("--------------------------------")
    print("VERİ GÜNCELLEME TAMAMLANDI")
    print("KAP kod sayısı:", len(symbols))
    print("Verisi alınan:", len(results))
    print("Verisi alınamayan:", len(errors))
    print("Kapsama oranı:", output["coverage_pct"], "%")
    print("Geçmiş veri:", HISTORY_DAYS, "gün")
    print("--------------------------------")


if __name__ == "__main__":
    main()
