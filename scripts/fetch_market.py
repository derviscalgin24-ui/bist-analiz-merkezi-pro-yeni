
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

def get_universe():
    response = requests.get(KAP_URL, headers=HEADERS, timeout=30)
    response.raise_for_status()
    companies = response.json()

    symbols = {}
    for company in companies:
        if not isinstance(company, dict):
            continue

        code = str(company.get("stockCode") or "").strip().upper()
        name = str(company.get("kapMemberTitle") or "").strip()

        if re.fullmatch(r"[A-Z0-9]{3,6}", code):
            symbols[code] = name

    if not symbols:
        raise RuntimeError("KAP hisse listesi alınamadı.")

    return symbols


def indicators(close):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    return {
        "rsi14": round(float(rsi.iloc[-1]), 2)
        if pd.notna(rsi.iloc[-1]) else None,
        "macd": round(float((ema12 - ema26).iloc[-1]), 4),
        "sma20": round(float(close.tail(20).mean()), 4),
        "sma50": round(float(close.tail(50).mean()), 4),
        "sma200": round(float(close.tail(200).mean()), 4)
        if len(close) >= 200 else None
    }


def main():
    universe = get_universe()
    symbols = list(universe.keys())

    results = []
    errors = []

    for start in range(0, len(symbols), 25):
        batch = symbols[start:start + 25]
        tickers = [symbol + ".IS" for symbol in batch]

        try:
            prices = yf.download(
                tickers,
                period="1y",
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=False
            )

            for symbol in batch:
                ticker = symbol + ".IS"

                try:
                    if isinstance(prices.columns, pd.MultiIndex):
                        if ticker in prices.columns.get_level_values(0):
                            df = prices[ticker]
                        elif ticker in prices.columns.get_level_values(1):
                            df = prices.xs(ticker, axis=1, level=1)
                        else:
                            errors.append(symbol)
                            continue
                    else:
                        df = prices

                    if "Close" not in df.columns:
                        errors.append(symbol)
                        continue

                    df = df.dropna(subset=["Close"])

                    if len(df) < 2:
                        errors.append(symbol)
                        continue

                    close = df["Close"].astype(float)
                    last = float(close.iloc[-1])
                    previous = float(close.iloc[-2])

                    item = {
                        "symbol": symbol,
                        "name": universe[symbol],
                        "price": round(last, 4),
                        "previous_close": round(previous, 4),
                        "change_pct": round(
                            (last / previous - 1) * 100, 2
                        ) if previous else None,
                        "open": round(float(df["Open"].iloc[-1]), 4),
                        "high": round(float(df["High"].iloc[-1]), 4),
                        "low": round(float(df["Low"].iloc[-1]), 4),
                        "volume": int(df["Volume"].iloc[-1]),
                        **indicators(close),
                        "date": str(df.index[-1].date()),
                        "source": "Yahoo Finance",
                        "delay_note": "Gecikmeli piyasa verisi"
                    }

                    results.append(item)

                except Exception as error:
                    print("Hisse hatası:", symbol, str(error))
                    errors.append(symbol)

        except Exception as error:
            print("Grup hatası:", str(error))
            errors.extend(batch)

        time.sleep(2)

    if not results:
        raise RuntimeError(
            "Hiçbir hisse verisi alınamadı. KAP veya Yahoo bağlantısını kontrol edin."
        )

    output = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "KAP + Yahoo Finance",
        "universe_count": len(symbols),
        "success_count": len(results),
        "error_count": len(set(errors)),
        "data": results
    }

    (DATA / "market.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    (DATA / "universe.json").write_text(
        json.dumps(universe, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("KAP şirket sayısı:", len(symbols))
    print("Verisi alınan hisse:", len(results))
    print("Hata sayısı:", len(set(errors)))


if __name__ == "__main__":
    main()
