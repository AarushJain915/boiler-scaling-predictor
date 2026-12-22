# ScaleWatch: predicting boiler scale from water chemistry

Hard water leaves scale inside boilers, which wastes fuel and overheats the tubes. ScaleWatch takes routine water-test values and predicts how much scale can form: **Low, Moderate or High**.

![ScaleWatch app](docs/screenshot.jpg)

## Try it

Download `docs/index.html` and open it in a browser. The trained model is inside the page, so it needs no install and no internet.

## How it works

1. **Real water:** 15,899 complete groundwater analyses from 16 Indian states (CGWB).
2. **Simulated boilers:** each water goes through 8 random boiler conditions in PHREEQC (softening, evaporation, heating, CO2 loss, precipitation), giving 127,192 labelled cases.
3. **Machine learning:** 8 models learn to predict the PHREEQC result. They are tested on map areas they never saw in training.

## Results

| Method | Agreement with PHREEQC |
|---|---|
| Langelier index at 25 °C (textbook method) | 35% |
| Hardness rule with tuned cut-offs | 98.3% |
| XGBoost, routine water tests only | 99.4% |
| **XGBoost, full lab analysis** | **99.6%** |

- About 4x fewer errors than the hardness rule. The gain is mostly on softened water.
- No High case was predicted as Low.
- Trained on 2019-2021 and tested on 2024 water: 99.6%.

The browser app uses smaller LightGBM models, so its answers can differ slightly from the notebook's XGBoost model.

## Limits

- **Accuracy here means agreement with PHREEQC, not with scale measured in real boilers.** It has not been tested on plant data.
- A simple hardness rule already does well. The model helps most in borderline softened water, and it also estimates which mineral forms and how much.
- Valid for groundwater-type feedwater at 120-230 °C and 1.5-30 cycles of concentration.

## Run it yourself

```
pip install -r requirements.txt
python make_dataset.py
jupyter notebook Boiler_Scaling_from_Water_Chemistry.ipynb
```

`make_dataset.py` runs all 127,192 simulations (about 7 minutes on 2 cores). It draws new random boiler conditions, so results differ slightly from the saved notebook: a rebuild gave 99.59% against the saved 99.61%.

## Files

| File | What it is |
|---|---|
| `Boiler_Scaling_from_Water_Chemistry.ipynb` | Main notebook with explanations and results |
| `docs/index.html` | The ScaleWatch app |
| `make_dataset.py` | Builds the labelled dataset |
| `india_all_years_clean.csv` | Cleaned CGWB water data |
| `llnl.dat` | PHREEQC thermodynamic database |
| `scripts/harmonise.py` | How the yearly CGWB tables were merged and cleaned (raw tables not included) |

## Credits

Built by Aarush Jain at BITS Pilani with help from Claude. Water data: Central Ground Water Board (CGWB), Ground Water Quality Data 2019-2024. Chemistry: PHREEQC (USGS) with the `llnl.dat` database.
