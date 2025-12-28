import pandas as pd
import yfinance as yf
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import os
import time
import requests
import io

# --- Configuration ---
CACHE_DIR = "cache"
STOCK_LIST_FILENAME = "EQUITY_L.csv"
STOCK_LIST_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
OUTPUT_FILE = "bullish_pivot_stocks.csv"
MAX_WORKERS = 10
HISTORY_PERIOD = "6mo"

def get_stock_list_path():
    """Returns the path to the stock list file."""
    repo_path = os.path.join("results", "Indices", STOCK_LIST_FILENAME)
    if os.path.exists(repo_path):
        return repo_path

    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)
    return os.path.join(CACHE_DIR, STOCK_LIST_FILENAME)

def download_nse_stock_list(filepath):
    """Downloads the list of NSE equity stocks."""
    print(f"Downloading NSE stock list from {STOCK_LIST_URL}...")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
    }
    try:
        response = requests.get(STOCK_LIST_URL, headers=headers, timeout=10)
        response.raise_for_status()
        with open(filepath, 'wb') as f:
            f.write(response.content)
        print(f"Stock list saved to {filepath}")
        return True
    except Exception as e:
        print(f"Failed to download stock list: {e}")
        return False

def get_nse_stocks():
    """Returns a list of NSE stock symbols."""
    filepath = get_stock_list_path()

    if not os.path.exists(filepath):
        success = download_nse_stock_list(filepath)
        if not success:
            print("Could not obtain stock list. Please ensure 'EQUITY_L.csv' is present.")
            return []

    try:
        df = pd.read_csv(filepath)
        df.columns = [c.strip() for c in df.columns]
        if 'SYMBOL' in df.columns:
            symbols = df['SYMBOL'].tolist()
            return [f"{s}.NS" for s in symbols]
        else:
            print(f"Error: 'SYMBOL' column not found in {filepath}")
            return []
    except Exception as e:
        print(f"Error reading stock list: {e}")
        return []

def calculate_pivot_points(df_daily):
    """
    Calculates Weekly Pivot Points from Daily Data.
    Returns the pivot point relevant for the *current* period.
    """
    if not isinstance(df_daily.index, pd.DatetimeIndex):
        df_daily.index = pd.to_datetime(df_daily.index)

    # Resample to Weekly (Ending Friday)
    # This aligns with NSE trading weeks.
    df_weekly = df_daily.resample('W-FRI').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    })

    if len(df_weekly) < 2:
        return None

    # Calculate Pivot for the week FOLLOWING the row's week.
    # Formula: (H + L + C) / 3 of the completed week.
    df_weekly['Pivot'] = (df_weekly['High'] + df_weekly['Low'] + df_weekly['Close']) / 3

    # We shift by 1 so that the 'Weekly_Pivot' column contains the pivot calculated from the PREVIOUS week.
    # This value represents the pivot level active for the "current" week represented by the row index.
    df_weekly['Weekly_Pivot'] = df_weekly['Pivot'].shift(1)

    # Get the pivot for the latest available date.
    # If today is Friday (market open or closed), the last row is the current week.
    # Its 'Weekly_Pivot' is derived from the previous week's data. This is correct.
    current_weekly_pivot = df_weekly['Weekly_Pivot'].iloc[-1]

    return current_weekly_pivot

def process_stock(symbol):
    """
    Fetches data and checks criteria for a single stock.
    Returns a dictionary of details if it matches, else None.
    """
    try:
        ticker = yf.Ticker(symbol)
        # Use auto_adjust=False to get unadjusted OHLC data for accurate Pivot Point calculations.
        # Adjusted data can skew historical High/Low levels used for Pivots.
        df = ticker.history(period=HISTORY_PERIOD, auto_adjust=False)

        if df.empty or len(df) < 30:
            return None

        # --- Calculate Indicators ---

        # 1. EMAs
        # Using 'Close' (unadjusted) to match standard charting for short/medium term EMAs.
        # Note: EMA26 is used as per original requirement (despite user feedback mentioning 24).
        df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
        df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()

        # 2. Weekly Pivot
        weekly_pivot = calculate_pivot_points(df)

        if pd.isna(weekly_pivot):
            return None

        # Latest Data Point
        current_close = df['Close'].iloc[-1]
        current_ema12 = df['EMA12'].iloc[-1]
        current_ema26 = df['EMA26'].iloc[-1]
        current_volume = df['Volume'].iloc[-1]

        # --- Screening Criteria ---

        # 1. Bullish Crossover / Trend: EMA12 > EMA26
        condition_1 = current_ema12 > current_ema26

        # 2. Price > Weekly Pivot
        condition_2 = current_close > weekly_pivot

        # 3. Distance Calculation
        pivot_dist_pct = ((current_close - weekly_pivot) / weekly_pivot)

        # 4. Range: 0% < Distance < 5%
        condition_3 = pivot_dist_pct > 0
        condition_4 = pivot_dist_pct < 0.05

        if condition_1 and condition_2 and condition_3 and condition_4:
            return {
                "Stock Symbol": symbol.replace(".NS", ""),
                "Stock Name": symbol, # Will map later
                "Current Price": round(current_close, 2),
                "Weekly Pivot Point": round(weekly_pivot, 2),
                "Distance from Pivot (%)": round(pivot_dist_pct * 100, 2),
                "EMA12 value": round(current_ema12, 2),
                "EMA26 value": round(current_ema26, 2),
                "Volume": current_volume,
                "Last Updated Date/Time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

        return None

    except Exception:
        return None

def main():
    print("Starting NSE Bullish Pivot Screener...")
    print(f"Configuration: Period={HISTORY_PERIOD}, Auto_Adjust=False, EMA=12/26")

    stocks = get_nse_stocks()
    if not stocks:
        print("No stocks found to process. Exiting.")
        return

    print(f"Found {len(stocks)} stocks to screen.")

    results = []
    start_time = time.time()
    processed_count = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_stock = {executor.submit(process_stock, stock): stock for stock in stocks}

        for future in as_completed(future_to_stock):
            try:
                data = future.result()
                if data:
                    results.append(data)
            except Exception:
                pass

            processed_count += 1
            if processed_count % 100 == 0:
                print(f"Processed {processed_count}/{len(stocks)} stocks...")

    print(f"Screening completed in {time.time() - start_time:.2f} seconds.")
    print(f"Total matching stocks: {len(results)}")

    if results:
        df_results = pd.DataFrame(results)
        df_results = df_results.sort_values(by="Distance from Pivot (%)", ascending=True)

        # Try to map names if file exists
        filepath = get_stock_list_path()
        try:
            df_equity = pd.read_csv(filepath)
            df_equity.columns = [c.strip() for c in df_equity.columns]
            if 'NAME OF COMPANY' in df_equity.columns:
                symbol_map = dict(zip(df_equity['SYMBOL'], df_equity['NAME OF COMPANY']))
                df_results['Stock Name'] = df_results['Stock Symbol'].map(symbol_map).fillna(df_results['Stock Symbol'])
        except Exception:
            pass

        cols = [
            "Stock Symbol", "Stock Name", "Current Price", "Weekly Pivot Point",
            "Distance from Pivot (%)", "EMA12 value", "EMA26 value",
            "Volume", "Last Updated Date/Time"
        ]
        df_results = df_results[cols]

        df_results.to_csv(OUTPUT_FILE, index=False)
        print(f"Results saved to {OUTPUT_FILE}")
        print("\nTop 5 Results:")
        print(df_results.head().to_string())
    else:
        print("No stocks matched the criteria.")

if __name__ == "__main__":
    main()
