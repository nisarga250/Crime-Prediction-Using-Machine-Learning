-- schema.sql
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    victim_age INTEGER NOT NULL,
    police_deployed INTEGER NOT NULL,
    city TEXT NOT NULL,
    victim_gender TEXT NOT NULL,
    weapon_used TEXT NOT NULL,
    crime_domain TEXT NOT NULL,
    case_closed TEXT NOT NULL,
    reported_hour INTEGER NOT NULL,
    reported_dayofweek INTEGER NOT NULL,
    reported_month INTEGER NOT NULL,
    occurrence_hour INTEGER NOT NULL,
    occurrence_dayofweek INTEGER NOT NULL,
    occurrence_month INTEGER NOT NULL,
    reporting_delay_hours INTEGER NOT NULL,
    predicted_crime TEXT NOT NULL,
    confidence REAL NOT NULL,
    shap_plot_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users (id)
);