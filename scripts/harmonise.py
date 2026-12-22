import pandas as pd, numpy as np, re
YEARS = ['2019', '2020', '2021', '2022', '2023', '2024']
CANON = {  # canonical name -> regex on header (case-insensitive), first match wins
    'State': r'^state', 'District': r'^district', 'Location': r'village|location|site|station',
    'Lat': r'latitude', 'Lon': r'longitude', 'Year': r'^year', 'Season': r'season',
    'pH': r'^ph$', 'EC': r'^ec', 'TDS': r'^tds', 'CO3': r'^co3', 'HCO3': r'^hco3', 'Cl': r'^cl',
    'SO4': r'^so4', 'NO3': r'^no3', 'TH': r'^th$|total hardness', 'Ca': r'^ca', 'Mg': r'^mg', 'Na': r'^na',
    'K': r'^k( |$)', 'F': r'^f( |$)', 'SiO2': r'^sio', 'WellID': r'well|gems'}
UNIT_JUNK = ['(mg/L)', '25 °C)', '25°C)', '(ppm)', '(ppb)']
def strip_subseq(s, pat):
    out, j = [], 0
    for ch in s:
        if j < len(pat) and ch == pat[j]: j += 1
        else: out.append(ch)
    return ''.join(out) if j == len(pat) else s
def to_num(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    if s == '' or s in ('-', '--', 'NA', 'N.A.', 'nan'): return np.nan
    if re.search(r'BDL|ND|<|nd|bdl', s): return 0.0
    if re.search(r'[A-Za-z°()/]', s):            # 2023 header text merged into values
        for p in UNIT_JUNK: s = strip_subseq(s, p)
    s = s.replace(',', '').replace(' ', '')
    try: return float(s)
    except ValueError: return np.nan
def coord(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    m = re.match(r"^\s*(\d+)\s*°\s*(\d+)?\s*'?\s*([\d.]+)?\s*\"?", s)
    if '°' in s and m:
        d, mi, se = float(m.group(1)), float(m.group(2) or 0), float(m.group(3) or 0); return d + mi / 60 + se / 3600
    try: return float(s)
    except ValueError: return np.nan
STATE_ALIAS = {'MP': 'MADHYA PRADESH', 'UP': 'UTTAR PRADESH', 'WB': 'WEST BENGAL', 'HP': 'HIMACHAL PRADESH',
    'J&K': 'JAMMU & KASHMIR', 'JAMMU AND KASHMIR': 'JAMMU & KASHMIR', 'ORISSA': 'ODISHA', 'TAMILNADU': 'TAMIL NADU',
    'A&N ISLANDS': 'ANDAMAN & NICOBAR', 'ANDAMAN & NICOBAR ISLANDS': 'ANDAMAN & NICOBAR', 'ANDAMAN AND NICOBAR ISLANDS': 'ANDAMAN & NICOBAR',
    'A & N ISLANDS': 'ANDAMAN & NICOBAR', 'PUDUCHERRY': 'PUDUCHERRY', 'PONDICHERRY': 'PUDUCHERRY', 'NCT OF DELHI': 'DELHI',
    'DADRA & NAGAR HAVELI': 'DNH & DD', 'DADRA AND NAGAR HAVELI AND DAMAN AND DIU': 'DNH & DD', 'DAMAN & DIU': 'DNH & DD',
    'CHATTISGARH': 'CHHATTISGARH', 'UTTARANCHAL': 'UTTARAKHAND', 'TELENGANA': 'TELANGANA'}
def norm_state(s):
    s = re.sub(r'\s+', ' ', str(s).upper().strip()); return STATE_ALIAS.get(s, s)
frames = []
for y in YEARS:
    r = pd.read_csv(f'cgwb/raw_{y}.csv', dtype=str)
    cols = {}
    for canon, pat in CANON.items():
        for h in r.columns:
            if h not in cols.values() and re.search(pat, h.strip(), re.I): cols[canon] = h; break
    d = pd.DataFrame({k: r[v] for k, v in cols.items()})
    for c in ['pH','EC','TDS','CO3','HCO3','Cl','SO4','NO3','TH','Ca','Mg','Na','K','F','SiO2']:
        d[c] = d[c].map(to_num) if c in d else np.nan
    d['Lat'] = d.Lat.map(coord); d['Lon'] = d.Lon.map(coord)
    sw = (d.Lat > 60) & (d.Lon < 40); d.loc[sw, ['Lat', 'Lon']] = d.loc[sw, ['Lon', 'Lat']].values   # swapped columns
    d['Year'] = int(y); d['Season'] = d['Season'].fillna('Pre-Monsoon') if 'Season' in d else 'Pre-Monsoon'
    d['State'] = d.State.map(norm_state); d['District'] = d.District.astype(str).str.upper().str.strip()
    d['src_rows'] = len(r); frames.append(d)
    print(y, 'mapped:', {k: v for k, v in cols.items()})
A = pd.concat(frames, ignore_index=True)
print('\nRaw rows per year:', A.groupby('Year').size().to_dict())
# ---------- QC ----------
A.loc[A.CO3.isna() & (A.pH < 8.3), 'CO3'] = 0
need = ['pH','EC','HCO3','CO3','Cl','SO4','Ca','Mg','Na','K']
q = A.dropna(subset=need).copy()
EQ = {'Ca':20.04,'Mg':12.15,'Na':22.99,'K':39.10,'HCO3':61.02,'CO3':30.0,'Cl':35.45,'SO4':48.03,'NO3':62.0}
cat = sum(q[i] / EQ[i] for i in ['Ca','Mg','Na','K']); an = sum(q[i].fillna(0) / EQ[i] for i in ['HCO3','CO3','Cl','SO4','NO3'])
q['CBE'] = 100 * (cat - an) / (cat + an)
ok = (q.CBE.abs() <= 10) & (q.Ca > 0) & (q.HCO3 + q.CO3 > 0) & q.pH.between(5, 10.5) & q.EC.between(20, 60000)
q = q[ok].copy()
q = q.drop_duplicates(subset=['Year','Season','State','District','Location','pH','EC','Ca','HCO3'])
q['TDS_used'] = q.TDS.where(q.TDS > 0).fillna(0.64 * q.EC)
q['Alk'] = q.HCO3 * 50 / 61 + q.CO3 * 50 / 30
# spatial group: 0.5-degree grid cell (~55 km), robust to name changes across years; fallback to district
cell = (np.floor(q.Lat / 0.5).astype('Int64').astype(str) + '_' + np.floor(q.Lon / 0.5).astype('Int64').astype(str))
valid = q.Lat.between(6, 38) & q.Lon.between(68, 98)
q['group'] = np.where(valid, 'cell_' + cell, 'dist_' + q.State + '|' + q.District)
q.to_csv('cgwb/india_all_years_clean.csv', index=False)
print('\nAfter QC rows per year:', q.groupby('Year').size().to_dict(), '| total', len(q))
print('Seasons:', q.groupby(['Year','Season']).size().to_dict())
print('States:', q.State.nunique(), sorted(q.State.unique()))
print('Spatial groups:', q.group.nunique(), '| valid coords %', round(valid.mean()*100, 1))
print('TDS/EC median', round((q.TDS / q.EC).median(), 3))
print(q[['pH','EC','Ca','Mg','HCO3','Alk','TDS_used']].describe().round(1).T[['min','50%','max']])
