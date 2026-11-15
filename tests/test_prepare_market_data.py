import csv
import subprocess
import sys
import zipfile
from pathlib import Path


def test_prepare_archive(tmp_path):
    archive = tmp_path / 'data.zip'
    member = 'sample/2022-09-15_options.csv'
    fields = ['underlying','quote_date','expiration','type','settlement_time','strike','bid','ask','underlying_close']
    rows = [
        ['SPX','2022-09-15','2022-10-21','call','AM','3900','124.4','125.4','3901.35'],
        ['SPX','2022-09-15','2022-10-21','call','AM','4000','73','73.7','3901.35'],
        ['SPXW','2022-09-15','2022-10-21','call','AM','3900','123','124','3901.35'],
        ['SPX','2022-09-15','2022-10-21','put','AM','3900','99','100','3901.35'],
        ['SPX','2022-09-15','2022-10-21','call','PM','3900','123','124','3901.35'],
        ['SPX','2022-09-15','2022-10-21','call','AM','6000','1','2','3901.35'],
    ]
    import io
    data = io.StringIO()
    writer = csv.writer(data)
    writer.writerow(fields)
    writer.writerows(rows)
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(member, data.getvalue())
    out = tmp_path / 'market_quotes.csv'
    project_root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(project_root / 'scripts/prepare_market_data.py'),
                    '--archive', str(archive), '--out', str(out)], check=True)
    with out.open() as f:
        assert list(csv.DictReader(f)) == [
            {'strike':'3900.0','bid':'124.4','ask':'125.4'},
            {'strike':'4000.0','bid':'73.0','ask':'73.7'},
        ]
