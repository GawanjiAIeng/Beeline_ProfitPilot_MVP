# Optional CSV import schema

The local interface accepts a **demo-compatible** CSV (not the organizer's unknown schema). It must have these columns:

- `subscriber_id` (unique string)
- `plan_idx` (integer 0–6, with 0=Start, 1=Lite, 2=Smart, 3=Plus, 4=Max, 5=Ultra, 6=Infinity)
- `current_plan` (one of the fictional plan names above)
- `monthly_fee_kzt`, `arpu_kzt`, `data_used_gb`, `included_data_gb`, `voice_minutes`, `tenure_months`, `active_days_30d` (numbers)
- `churn_risk` (number from 0 to 1)
- `region` (text), `preferred_channel` (Push, SMS, In-app or Call)
- `marketing_consent` (true/false or 1/0)

The app computes `utilization` and `segment`. Training remains on **demo fictional history**, including for uploaded CSV: user-supplied subscribers are scored with a synthetic model only. Do not upload actual customer data without privacy controls.
