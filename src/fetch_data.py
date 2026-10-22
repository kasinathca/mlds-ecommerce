"""Download and verify the original public UCI dataset, dataset ID 468.

The website never downloads data and requires no network. This helper is only
needed for reproducible re-training when the original CSV is not present.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/'data/raw/online_shoppers_intention.csv'
UCI_URL='https://archive.ics.uci.edu/static/public/468/online%2Bshoppers%2Bpurchasing%2Bintention%2Bdataset.zip'
MIRROR='https://raw.githubusercontent.com/Bhavya-Chellapandian/online-shoppers-purchasing-intention-dataset/main/online_shoppers_intention.csv'
HEADER=['Administrative','Administrative_Duration','Informational','Informational_Duration',
        'ProductRelated','ProductRelated_Duration','BounceRates','ExitRates','PageValues',
        'SpecialDay','Month','OperatingSystems','Browser','Region','TrafficType',
        'VisitorType','Weekend','Revenue']

def validate_csv_bytes(body:bytes)->dict:
    rows=list(csv.DictReader(io.StringIO(body.decode('utf-8-sig'))))
    if not rows:raise ValueError('CSV is empty')
    if list(rows[0].keys())!=HEADER:raise ValueError('CSV columns do not match UCI schema')
    if len(rows)!=12330:raise ValueError(f'Expected 12,330 sessions, found {len(rows)}')
    counts={k:sum(x['Revenue'].strip().upper()==k for x in rows) for k in ['TRUE','FALSE']}
    if counts!={'TRUE':1908,'FALSE':10422}:raise ValueError(f'Unexpected label distribution: {counts}')
    return {'rows':len(rows),'labels':counts,'sha256':hashlib.sha256(body).hexdigest()}

def get_bytes(url):
    with urlopen(Request(url,headers={'User-Agent':'PurchaseIntent-Edu/1.0'}),timeout=35) as response:
        body=response.read(5_000_001)
    if len(body)>5_000_000:raise ValueError('Dataset download unexpectedly large')
    if body.startswith(b'PK'):
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            filenames=[name for name in z.namelist() if name.lower().endswith('online_shoppers_intention.csv')]
            if not filenames:raise ValueError('UCI archive lacks expected CSV')
            return z.read(filenames[0])
    return body

def main():
    p=argparse.ArgumentParser();p.add_argument('--mirror',action='store_true',help='Use attributed GitHub mirror of UCI CSV')
    p.add_argument('--verify-only',action='store_true',help='Validate an existing local copy');args=p.parse_args()
    if args.verify_only:
        if not DEST.exists():raise FileNotFoundError(f'Place source CSV at {DEST}')
        print(validate_csv_bytes(DEST.read_bytes()));return
    url=MIRROR if args.mirror else UCI_URL
    print('Downloading dataset from:',url)
    body=get_bytes(url)
    print('Validated:',validate_csv_bytes(body))
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_bytes(body)
    print('Saved original CSV:',DEST)

if __name__=='__main__':main()
