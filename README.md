# ToolWearAI

ML-Based Tool Wear Prediction in CNC Machines — final-year mini project at Basaveshwar Engineering College (BEC), Bagalkot (Dept. of AI & ML: Saniya M K, Keertana Kattimani, Shalini Y.).

## Phase Status
Currently at **Phase 0 (Plan & Scaffold)**. See [PROGRESS.md](PROGRESS.md) and [docs/DATA.md](docs/DATA.md).

## Quick Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_data.py
pytest
streamlit run app/main.py
```
