# Dashboard

**Live:** https://elnino-palm-oil.streamlit.app

Streamlit app with five tabs: **Outlook 2027**, **The El Niño effect** (lag profiles, event explorer,
strength vs damage, robustness), **By state**, **Forecast lab** (pick a horizon, compare models,
Diebold–Mariano tests) and **Data & method**.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

It reads only `dashboard/data/` (about 0.9 MB), written by `src/export_dashboard_data.py`, so it runs
on Streamlit Community Cloud without the pipeline. Deploy: New app → this repository → main file
`dashboard/app.py`. Theme colours live in `.streamlit/config.toml` at the repository root.
