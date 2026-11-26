import pandas as pd
import numpy as np
from pathlib import Path

# Run from the project root, or use the fallback when launched inside notebooks/.
ROOT = Path.cwd()
if not (ROOT / "data" / "raw" / "digital_banking_clickstream.csv").exists():
    ROOT = ROOT.parent
RAW = ROOT / "data" / "raw" / "digital_banking_clickstream.csv"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)
print("Raw shape:", df.shape)
print(df.head(3).to_string(index=False))
print("Missing values:", df.isna().sum().to_dict())
print("Duplicate event IDs:", df.event_id.duplicated().sum())

# Cleaning and preprocessing: standardize text, parse dates, enforce numeric types.
text_cols = ["event_id", "customer_id", "session_id", "event_name", "page_name", "device_type", "channel", "product", "city"]
for col in text_cols:
    df[col] = df[col].astype("string").str.strip()
for col in ["event_timestamp", "session_start"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")
for col in ["journey_step", "converted"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove exact duplicate events, then invalid critical records.
df = df.drop_duplicates(subset="event_id", keep="first")
invalid = (df[["session_id", "customer_id", "event_timestamp", "session_start", "journey_step", "converted"]].isna().any(axis=1)
           | ~df["journey_step"].between(1, 6)
           | ~df["converted"].isin([0, 1])
           | (df["event_timestamp"] < df["session_start"]))
print("Invalid records removed:", int(invalid.sum()))
df = df.loc[~invalid].copy()
df["journey_step"] = df["journey_step"].astype(int)
df["converted"] = df["converted"].astype(int)
df = df.sort_values(["session_id", "event_timestamp", "journey_step"])

# NumPy feature engineering: session duration, weekday, and activity segments.
session = df.groupby("session_id", as_index=False).agg(
    customer_id=("customer_id", "first"), session_start=("session_start", "min"),
    last_event=("event_timestamp", "max"), device_type=("device_type", "first"),
    channel=("channel", "first"), product=("product", "first"), city=("city", "first"),
    events_per_session=("event_id", "count"), max_journey_step=("journey_step", "max"),
    converted=("converted", "max"))
session["session_duration_seconds"] = (session["last_event"] - session["session_start"]).dt.total_seconds().clip(lower=0)
session["session_date"] = session["session_start"].dt.date
session["day_of_week"] = session["session_start"].dt.day_name()
session["session_hour"] = session["session_start"].dt.hour
session["month"] = session["session_start"].dt.to_period("M").astype(str)
session["duration_segment"] = np.select(
    [session["session_duration_seconds"] < 120, session["session_duration_seconds"] < 300],
    ["Short (<2 min)", "Medium (2–5 min)"], default="Long (5+ min)")
session["journey_stage_reached"] = session["max_journey_step"].map({1:"Login",2:"Product View",3:"Application Start",4:"Details Entered",5:"Verification",6:"Submitted"})
session = session.drop(columns="last_event")

# EDA: key performance indicators and categorical comparisons.
kpis = pd.DataFrame([{
    "sessions":session.session_id.nunique(), "unique_customers":session.customer_id.nunique(),
    "conversions":int(session.converted.sum()), "conversion_rate_pct":round(100*session.converted.mean(),2),
    "avg_duration_seconds":round(session.session_duration_seconds.mean(),2),
    "avg_events_per_session":round(session.events_per_session.mean(),2)}])

def breakdown(col):
    result = session.groupby(col, dropna=False).agg(sessions=("session_id","nunique"), conversions=("converted","sum"), avg_duration_seconds=("session_duration_seconds","mean")).reset_index()
    result["conversion_rate_pct"] = (100*result["conversions"]/result["sessions"]).round(2)
    result["avg_duration_seconds"] = result["avg_duration_seconds"].round(2)
    return result.sort_values("sessions", ascending=False)

# Funnel reach is based on each session's highest observed journey step.
stages = [(1,"login"),(2,"product_view"),(3,"application_start"),(4,"details_entered"),(5,"verification"),(6,"application_submitted")]
funnel = pd.DataFrame([{"journey_step":i,"event_name":name,"sessions":int((session.max_journey_step>=i).sum())} for i,name in stages])
funnel["step_conversion_rate_pct"] = (100*funnel.sessions/funnel.sessions.shift(1).fillna(funnel.sessions.iloc[0])).round(2)
funnel["overall_reach_pct"] = (100*funnel.sessions/len(session)).round(2)
funnel["dropoff_from_previous"] = funnel.sessions.shift(1).fillna(funnel.sessions.iloc[0]).astype(int)-funnel.sessions

monthly = breakdown("month")
print("\nKPIs\n", kpis.to_string(index=False))
print("\nDevice breakdown\n",breakdown("device_type").to_string(index=False))
print("\nFunnel\n",funnel.to_string(index=False))

session.to_csv(OUT/"session_level_features.csv",index=False)
kpis.to_csv(OUT/"kpi_summary.csv",index=False)
funnel.to_csv(OUT/"funnel_summary.csv",index=False)
monthly.to_csv(OUT/"monthly_summary.csv",index=False)
for col in ["device_type","channel","product","city","day_of_week","duration_segment"]:
    breakdown(col).to_csv(OUT/f"{col}_summary.csv",index=False)
print("\nSaved processed files to",OUT)
