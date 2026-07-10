"""Streamlit dashboard for browsing attendance CSVs written by take_attendance.py."""
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

BASE_DIR = Path(__file__).resolve().parent
ATTENDANCE_DIR = BASE_DIR / "Attendance"

st.set_page_config(page_title="S.A.F.E. Attendance Dashboard")
st.title("S.A.F.E. Attendance Dashboard")

refresh_count = st_autorefresh(interval=2000, limit=100, key="attendance_autorefresh")
st.caption(f"Auto-refreshing every 2s (refresh #{refresh_count}, last checked {datetime.now().strftime('%H:%M:%S')})")

today = datetime.now().strftime("%d-%m-%Y")
csv_files = sorted(ATTENDANCE_DIR.glob("Attendance_*.csv"), reverse=True)

if not csv_files:
    st.write(f"No attendance records found yet in {ATTENDANCE_DIR}.")
else:
    labels = [f.stem.replace("Attendance_", "") for f in csv_files]
    default_index = labels.index(today) if today in labels else 0
    selected_label = st.selectbox("Attendance date", labels, index=default_index)
    selected_file = csv_files[labels.index(selected_label)]

    df = pd.read_csv(selected_file)
    st.write(f"Attendance records for {selected_label}:")
    st.dataframe(df.style.highlight_max(axis=0))
