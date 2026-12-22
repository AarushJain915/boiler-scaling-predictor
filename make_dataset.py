"""Build dataset.parquet: every complete CGWB water x 8 random boiler conditions, labelled with PHREEQC.

Usage:  python make_dataset.py            (all waters)
        python make_dataset.py 500        (first 500 waters, quick check)

Conditions follow section 3 of the notebook: temperature 120-230 C, cycles of concentration (COC)
1.5-30 (log-uniform), softener off for 20% of cases, otherwise removing 80-99.99% of hardness.
The random draw is new, so results match the saved notebook outputs closely but not digit for digit.
"""
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
MINERALS = {'Calcite': 100.09, 'Anhydrite': 136.14, 'SiO2(am)': 60.08, 'Brucite': 58.32, 'Chrysotile': 277.11}
NAMES = ['CaCO3', 'CaSO4', 'Silica', 'Mg(OH)2', 'Serpentine']
IONS = ['pH', 'Ca', 'Mg', 'Na', 'K', 'Cl', 'SO4', 'NO3', 'F', 'SiO2', 'Alk']
LOG_PCO2, PER_WATER, CHUNK = -3.5, 8, 400
IP = None


def start_phreeqc():
    global IP
    from phreeqpython import PhreeqPython
    IP = PhreeqPython(database_directory=HERE, database='llnl.dat').ip


def load_waters():
    d = pd.read_csv(HERE / 'india_all_years_clean.csv', low_memory=False)
    d = d.dropna(subset=['pH', 'Ca', 'Mg', 'Na', 'K', 'Cl', 'SO4', 'HCO3', 'CO3', 'SiO2'])
    d = d[(d.SiO2 > 0) & (d.SiO2 < 150)].reset_index(drop=True)
    d['Alk'] = d.HCO3 * 50 / 61.02 + d.CO3 * 50 / 30.0
    d[['NO3', 'F']] = d[['NO3', 'F']].fillna(0)
    return d


def make_cases(d, seed=0):
    rng = np.random.default_rng(seed)
    L = d.loc[d.index.repeat(PER_WATER), IONS + ['EC', 'Year', 'State', 'group']].rename_axis('water_id').reset_index()
    n = len(L)
    L['T'] = rng.uniform(120, 230, n)
    L['COC'] = np.exp(rng.uniform(np.log(1.5), np.log(30), n))
    r = np.where(rng.random(n) < 0.2, 0.0, 1 - 10 ** rng.uniform(-4, np.log10(0.2), n))
    L['softener_removal'] = r
    # ion exchange: Ca and Mg out, equivalent Na in
    L['Na'] += (L.Ca / 20.04 + L.Mg / 12.15) * r * 22.99
    L['Ca'] *= 1 - r
    L['Mg'] *= 1 - r
    L = L.rename(columns={c: f'f_{c}' for c in IONS + ['EC']})
    L['f_hardness'] = L.f_Ca * 50 / 20.04 + L.f_Mg * 50 / 12.15
    return L


def block(i, q):
    return (f"SOLUTION {i}\n temp 25\n units mg/l\n pH {q.f_pH:.3f}\n Ca {max(q.f_Ca, 1e-4):.5g}\n Mg {max(q.f_Mg, 1e-4):.5g}\n"
            f" Na {q.f_Na:.5g}\n K {q.f_K:.5g}\n Cl {q.f_Cl:.5g}\n S(6) {q.f_SO4:.5g} as SO4\n N(5) {q.f_NO3:.5g} as NO3\n"
            f" F {q.f_F:.5g}\n Si {q.f_SiO2:.5g} as SiO2\n Alkalinity {q.f_Alk:.5g} as CaCO3\n"
            f"REACTION {i}\n H2O -1\n {55.51 * (1 - 1 / q.COC):.5f} moles\n"
            f"REACTION_TEMPERATURE {i}\n {q.T}\nEQUILIBRIUM_PHASES {i}\n CO2(g) {LOG_PCO2} 10\nSAVE SOLUTION {i}\nEND\n"
            f"USE SOLUTION {i}\nREACTION_TEMPERATURE {i + 10**6}\n {q.T}\nEQUILIBRIUM_PHASES {i + 10**6}\n"
            + ''.join(f" {m} 0 0\n" for m in MINERALS) + "END\n")


def run_chunk(c):
    minerals = ' '.join(MINERALS)
    IP.run_string(f"SELECTED_OUTPUT\n -reset false\n -state true\n -pH true\n -si {minerals}\n -equilibrium_phases {minerals}\nEND\n"
                  + ''.join(block(k, q) for k, q in enumerate(c.itertuples(), 1)))
    out = IP.get_selected_output_array()
    col = {h: j for j, h in enumerate(out[0])}
    rows = [r for r in out[1:] if r[col['state']] == 'react']
    if len(rows) != 2 * len(c):
        raise RuntimeError(f'PHREEQC returned {len(rows)} rows for {len(c)} cases')
    res = [[a[col['pH']]] + [a[col[f'si_{m}']] for m in MINERALS]
           + [max(b[col[f'd_{m}']], 0) * w * 1000 for m, w in MINERALS.items()]
           for a, b in zip(rows[0::2], rows[1::2])]
    names = ['pH_boiler'] + [f'SI_{n}' for n in NAMES] + [f'mg_{n}' for n in NAMES]
    return pd.concat([c, pd.DataFrame(res, columns=names, index=c.index)], axis=1)


if __name__ == '__main__':
    d = load_waters()
    if len(sys.argv) > 1:
        d = d.head(int(sys.argv[1]))
    L = make_cases(d)
    chunks = [L.iloc[i:i + CHUNK] for i in range(0, len(L), CHUNK)]
    done = []
    with Pool(cpu_count(), initializer=start_phreeqc) as pool:
        for k, part in enumerate(pool.imap(run_chunk, chunks), 1):
            done.append(part)
            if k % 20 == 0 or k == len(chunks):
                print(f'{k}/{len(chunks)} chunks', flush=True)
    L = pd.concat(done)
    L.to_parquet(HERE / 'dataset.parquet')
    print(f'saved dataset.parquet: {len(L):,} cases from {L.water_id.nunique():,} waters')
