"""Extract a reproducible SPX call chain from the historical ZIP archive.

Usage:
    python scripts/prepare_market_data.py \
        --archive data/options_sample_2022H2.zip \
        --out data/market_quotes.csv

Keeps raw archive untouched. No fabricated or substituted quote values.
"""

import argparse
import csv
import io
import json
import math
import zipfile
from datetime import date
from pathlib import Path

QUOTE_DATE = "2022-09-15"
EXPIRATION = "2022-10-21"
MIN_STRIKE = 3300.0
MAX_STRIKE = 4500.0


def normalized_day(value):
    value = str(value).strip()
    if len(value) >= 10 and value[:10] == QUOTE_DATE:
        return value[:10]
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return value


def extract(archive, out):
    archive, out = Path(archive), Path(out)
    with zipfile.ZipFile(archive) as z:
        candidates = [n for n in z.namelist()
                      if n.lower().endswith("2022-09-15_options.csv")]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one CSV for {QUOTE_DATE}; found {candidates}")
        source = candidates[0]
        with z.open(source) as binary:
            reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
            required = {'underlying', 'quote_date', 'expiration', 'type', 'settlement_time',
                        'strike', 'bid', 'ask', 'underlying_close'}
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Missing columns in source CSV: {sorted(missing)}")
            accepted = {}
            spots = set()
            for row in reader:
                if row['underlying'].strip().upper() != 'SPX':
                    continue
                if normalized_day(row['quote_date']) != QUOTE_DATE:
                    continue
                if normalized_day(row['expiration']) != EXPIRATION:
                    continue
                if row['type'].strip().lower() not in {'call', 'c'}:
                    continue
                if row['settlement_time'].strip().upper() != 'AM':
                    continue
                try:
                    strike = float(row['strike'])
                    bid = float(row['bid'])
                    ask = float(row['ask'])
                    spot = float(row['underlying_close'])
                except (TypeError, ValueError):
                    continue
                if not all(map(math.isfinite, (strike, bid, ask, spot))):
                    continue
                if not (MIN_STRIKE <= strike <= MAX_STRIKE and bid > 0 and ask >= bid and spot > 0):
                    continue
                quote = (strike, bid, ask)
                if strike in accepted and accepted[strike] != quote:
                    raise ValueError(f"Conflicting duplicate strike: {strike}")
                accepted[strike] = quote
                spots.add(spot)
    if not accepted:
        raise ValueError('No quotes match the requested date, expiry, and filters')
    if len(spots) != 1:
        raise ValueError(f'Conflicting underlying_close values: {sorted(spots)}')
    rows = [accepted[k] for k in sorted(accepted)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['strike', 'bid', 'ask'])
        writer.writerows(rows)
    return {'source_archive': archive.name, 'source_member': source,
            'quote_date': QUOTE_DATE, 'expiration': EXPIRATION,
            'underlying': 'SPX', 'option_type': 'call', 'settlement_time': 'AM',
            'min_strike': MIN_STRIKE, 'max_strike': MAX_STRIKE,
            'number_of_quotes': len(rows), 'underlying_close': next(iter(spots)),
            'output_csv': str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default='data/options_sample_2022H2.zip')
    parser.add_argument('--out', default='data/market_quotes.csv')
    args = parser.parse_args()
    print(json.dumps(extract(args.archive, args.out), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
