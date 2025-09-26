import utils
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

df = utils.mock.copy()

# Add filtered data as columns to the DataFrame
df['filtered_angle'] = utils.filtered_angle
df['filtered_emg'] = utils.filtered_emg
df['filtered_tension'] = utils.filtered_tension

#Basic Logic
def check_assist(knee_angle, emg_signal, tension_N):
    if emg_signal > 0.8:
        return "rest"
    elif knee_angle >= 130:
        return "alarm"
    elif emg_signal > 0.6 and knee_angle < 100:
        return "assist"
    elif knee_angle > 100 and tension_N > 45:
        return "warn"
    else:
        return "normal"

def tension_adjust(ang, emg1, tens):
    status = check_assist(ang, emg1, tens)
    if status not in ["normal", "rest", "assist"]:
        return "Increasing tension"
    return "Tension is okay"

results = []
for i in range(len(utils.filtered_angle)):
    angle = utils.filtered_angle[i]
    emg = utils.filtered_emg[i]
    tension = utils.filtered_tension[i]
    state = check_assist(angle, emg, tension)
    band_state = tension_adjust(angle, emg, tension)
    results.append((state, band_state))

# Now this will work because filtered_emg column exists
df['fatigue_label'] = (df['filtered_emg'] > 0.7).astype(int)

model = RandomForestClassifier()
X = df[["filtered_angle", "filtered_emg", "filtered_tension"]]
y = df["fatigue_label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
report = classification_report(y_test, y_pred)

def label_gait_phase(angle, emg, tension):
    if angle > 100 and emg < 0.3:
        return "rest"
    elif emg > 0.6 and angle < 100:
        return "swing"
    elif emg > 0.7 and tension < 5:
        return "lift"
    elif angle < 100 and tension > 15:
        return "stance"
    else:
        return "unknown"

df['gait_phase'] = [
    label_gait_phase(a, e, t)
    for a, e, t in zip(df['filtered_angle'], df['filtered_emg'], df['filtered_tension'])
]

# Drop rows labeled as unknown
df = df[df['gait_phase'] != 'unknown']

#AI
X = df[["filtered_angle", "filtered_emg", "filtered_tension"]]
y = df["gait_phase"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
clf = RandomForestClassifier()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))