# ProfitPilot

**AI-assisted telecom tariff campaign intelligence**

ProfitPilot is a local-first Streamlit MVP that scores tariff-upgrade opportunities, builds a budget-constrained campaign portfolio, and provides interactive dashboards for campaign analysis.

> Independent demonstration project. ProfitPilot is not affiliated with Beeline, and all customers, tariffs, conversion outcomes, and KPIs are fictional.

## Dashboard Preview

![ProfitPilot dashboard](docs/profitpilot-dashboard.png)

### All Screens Combined

![ProfitPilot screenshot collage](docs/screenshots/profitpilot-screenshot-collage.png)

### Full-screen Gallery

| Overview | Portfolio metrics |
|---|---|
| ![App overview](docs/screenshots/00-overview.png) | ![Portfolio metrics](docs/screenshots/00-dashboard-metrics.png) |

| Mission control | Mission control — portfolio charts |
|---|---|
| ![Mission control](docs/screenshots/01-mission-control.png) | ![Mission control charts](docs/screenshots/01-mission-control-continued.png) |

| Campaign studio | Campaign studio — campaign details |
|---|---|
| ![Campaign studio](docs/screenshots/02-campaign-studio.png) | ![Campaign studio details](docs/screenshots/02-campaign-studio-continued.png) |

| Subscriber explorer | Subscriber explorer — customer table |
|---|---|
| ![Subscriber explorer](docs/screenshots/03-subscriber-explorer.png) | ![Subscriber table](docs/screenshots/03-subscriber-explorer-continued.png) |

| Model lab | Model lab — calibration |
|---|---|
| ![Model lab](docs/screenshots/04-model-lab.png) | ![Model calibration](docs/screenshots/04-model-lab-continued.png) |

| How it works | How it works — limitations |
|---|---|
| ![Decision workflow](docs/screenshots/05-how-it-works.png) | ![Workflow limitations](docs/screenshots/05-how-it-works-continued.png) |

## Highlights

- Recommends up to 10 tariff upgrade campaigns
- Enforces marketing budget and contact-count limits
- Prevents duplicate subscriber contact across selected campaigns
- Requires marketing consent for every eligible subscriber
- Supports CSV upload using the demo-compatible [import schema](data/SCHEMA.md)
- Exports campaign plans and subscriber assignments
- Includes an exploratory simulated channel-pilot sandbox
- Runs entirely locally with no API key, GPU, or real customer data

## Application Flow

```mermaid
flowchart LR
    A["Subscriber source"] --> B["Synthetic data or CSV import"]
    B --> C["Schema and consent validation"]
    C --> D["Offer candidate generation"]
    D --> E["Logistic propensity model"]
    E --> F["Expected gross and net uplift"]
    F --> G["Greedy budget optimizer"]
    G --> H["Campaign portfolio"]
    G --> I["Unique subscriber assignments"]
    H --> J["Mission control dashboard"]
    H --> K["CSV exports"]
    I --> J
```

## Architecture

```mermaid
flowchart TD
    subgraph UI["Streamlit Interface"]
        APP["app.py"]
        SIDEBAR["Budget, campaign, contact, and horizon controls"]
        TABS["Mission control · Campaign studio · Explorer · Model lab"]
    end

    subgraph Engine["Python Decision Engine"]
        DATA["engine/data.py<br/>Synthetic customers and historical offers"]
        MODEL["engine/model.py<br/>Feature engineering and logistic regression"]
        OPT["engine/optimizer.py<br/>Portfolio selection and pilot simulation"]
    end

    subgraph Inputs["Local Data"]
        CSV["data/subscribers.csv"]
        UPLOAD["Optional demo-compatible CSV"]
        SCHEMA["data/SCHEMA.md"]
    end

    subgraph Outputs["Exports"]
        PLAN["campaign_plan.csv"]
        ASSIGN["campaign_assignments.csv"]
        PILOT["pilot_simulation.csv"]
    end

    CSV --> DATA
    UPLOAD --> APP
    SCHEMA -. documents .-> UPLOAD
    APP --> SIDEBAR
    APP --> TABS
    DATA --> MODEL
    MODEL --> OPT
    SIDEBAR --> OPT
    OPT --> TABS
    OPT --> PLAN
    OPT --> ASSIGN
    OPT --> PILOT
```

## Economics

```text
Expected gross uplift =
P(accept upgrade) × (target tariff fee - current ARPU) × horizon months

Expected net uplift =
Expected gross uplift - contact cost
```

A subscriber can receive only one selected campaign. The contact cost is included whether or not a subscriber accepts. Values use fictional KZT. The optimizer is a feasible greedy heuristic, not a claim of globally optimal integer-programming results.

## Project Structure

```text
app.py                 Streamlit application and dashboard
demo_cli.py            Reproducible headless pipeline
engine/
  data.py              Synthetic 23,441-subscriber dataset and history
  model.py             Logistic regression training and scoring
  optimizer.py         Budget-aware campaign portfolio selection
data/
  subscribers.csv      Bundled fictional subscriber dataset
  SCHEMA.md            CSV upload specification
tests/
  test_engine.py       Model, constraint, and data-validation tests
outputs/               CLI CSV exports
```

## Quick Start

### Windows

Python 3.10 or newer is required; Python 3.11 or 3.12 is recommended.

```powershell
cd Beeline_ProfitPilot_MVP
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

You can also double-click [START_WINDOWS.bat](START_WINDOWS.bat).

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe demo_cli.py
```

The CLI writes campaign, assignment, and pilot-export files to [outputs/](outputs/).

## Dashboard Sections

1. **Mission control**: net and gross uplift, spend, contacts, campaigns, and portfolio charts
2. **Campaign studio**: ranked campaigns, assignments, CSV exports, and simulated pilots
3. **Subscriber explorer**: region, plan, and usage-segment filtering
4. **Model lab**: holdout AUC, average precision, Brier score, and calibration
5. **How it works**: pipeline and scientific limitations

## Scientific and Data Limitations

- The model learns from synthetic historical offers, not real customer behavior.
- ROC AUC and Brier score describe recovery of the fictional process.
- Ordinary propensity is not causal uplift.
- Channel pilots are simulations, not live randomized experiments.
- CSV imports use this project's demo schema, not an official organizer schema.
- Results must not be presented as validated Beeline outcomes or benchmark submissions.
- No real PII or sensitive customer data is required or should be uploaded.

## Troubleshooting

- If `py` is unavailable, use `python` instead.
- If port 8501 is occupied, run `python -m streamlit run app.py --server.port 8502`.
- If CSV upload fails, verify fields and values against [data/SCHEMA.md](data/SCHEMA.md).
- If dependencies fail to install, recreate the virtual environment with a supported Python version.

## Potential Enhancements

- Causal uplift modeling from randomized trials
- Mixed-integer campaign optimization
- Sequential multi-wave pilot allocation
- Retention and customer-lifetime-value modeling
- Fairness and contact-frequency controls
- Confidence intervals and scenario analysis
- Production data adapters and evaluator integration
