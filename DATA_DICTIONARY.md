# Data dictionary

## Raw event-level CSV
| Field | Meaning |
|---|---|
| event_id | Unique event identifier |
| customer_id | Synthetic customer identifier |
| session_id | Synthetic session identifier |
| event_timestamp | Time of the event |
| event_name | Journey action |
| page_name | Page associated with event |
| journey_step | Stage number (1–6) |
| device_type | Mobile, Desktop, Tablet |
| channel | Acquisition channel |
| product | Banking product |
| city | Synthetic customer city |
| session_start | Session start timestamp |
| converted | 1 if application completed, otherwise 0 |

## Derived session-level features
- `events_per_session`: event count per session
- `max_journey_step`: furthest observed journey stage
- `session_duration_seconds`: time between session start and final observed event
- `session_date`, `day_of_week`, `session_hour`, `month`: date-derived features
- `duration_segment`: NumPy-based short/medium/long session duration grouping
- `journey_stage_reached`: descriptive label for furthest stage

All data is synthetic; session-level conversion and progress are descriptive outcomes, not early-prediction features.
