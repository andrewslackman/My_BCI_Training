import csv
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from scipy.io import loadmat
from scipy.signal import welch, butter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).parent
data_folder = folder / "data"
data_folder.mkdir(exist_ok=True)
torch.set_num_threads(1)


def read_file(filename):
    path = data_folder / filename
    if not path.exists():
        url = "https://huggingface.co/datasets/EEGDash/eeg-mi-datasets/resolve/main/"
        url += "BNCI2014_004/MNE-bnci-data/~bci/database/004-2014/"
        print("Downloading", filename)
        download = path.with_suffix(".part")
        urlretrieve(url + filename, download)
        download.rename(path)
    return loadmat(path, simplify_cells=True)["data"]


def get_trials(sessions):
    trials = []
    labels = []
    for session in sessions:
        samples_per_second = session["fs"]
        for i in range(len(session["trial"])):
            start = int(session["trial"][i]) - 1
            cue = start + 3 * samples_per_second
            end = cue + 4 * samples_per_second
            eeg = session["X"][cue:end, :3]
            trials.append(eeg.T)
            labels.append(int(session["y"][i]) - 1)
    return trials, labels


def get_features(trials):
    frequencies, power = welch(trials, fs=250, nperseg=250)
    features = []
    for trial in power:
        mu = []
        beta = []
        for electrode in trial:
            mu.append(sum(electrode[8:13]))
            beta.append(sum(electrode[13:31]))
        features.append(mu + beta)
    return np.log(features)


def train_network(model, train_data, train_labels, test_data):
    inputs = torch.tensor(train_data, dtype=torch.float32)
    answers = torch.tensor(train_labels, dtype=torch.long)
    test_inputs = torch.tensor(test_data, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_function = nn.CrossEntropyLoss()

    for epoch in range(20):
        order = torch.randperm(len(answers))
        for batch in order.split(32):
            scores = model(inputs[batch])
            loss = loss_function(scores, answers[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        scores = model(test_inputs)
        return scores.argmax(dim=1).numpy()


def predict(train_eeg, train_labels, test_eeg):
    torch.manual_seed(42)
    train_eeg = np.array(train_eeg)
    test_eeg = np.array(test_eeg)
    scaler = StandardScaler()
    train_features = scaler.fit_transform(get_features(train_eeg))
    test_features = scaler.transform(get_features(test_eeg))

    logistic = LogisticRegression()
    logistic.fit(train_features, train_labels)
    logistic_guess = logistic.predict(test_features)

    mlp = nn.Sequential(
        nn.Linear(6, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )
    mlp_guess = train_network(mlp, train_features, train_labels, test_features)

    band = butter(4, [8, 30], fs=250, btype="bandpass", output="sos")
    train_signals = sosfilt(band, train_eeg)
    test_signals = sosfilt(band, test_eeg)
    cnn = nn.Sequential(
        nn.Conv1d(3, 16, 51, stride=5),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.AvgPool1d(5),
        nn.Conv1d(16, 8, 3),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(8, 2)
    )
    cnn_guess = train_network(cnn, train_signals, train_labels, test_signals)
    return [logistic_guess, mlp_guess, cnn_guess]


rows = []
total_correct = np.zeros(6)  # Three models without practice, then three with practice
total_trials = 0

for number in range(1, 10):
    person = "B0" + str(number)
    print("Testing", person)
    training_sessions = read_file(person + "T.mat")  # Sessions 1 to 3
    train_eeg, train_labels = get_trials(training_sessions)
    correct = np.zeros(6)
    count = 0

    for session in read_file(person + "E.mat"):  # Sessions 4 and 5
        eeg, labels = get_trials([session])
        test_eeg = eeg[20:]
        test_labels = labels[20:]

        before = predict(train_eeg, train_labels, test_eeg)
        extra_eeg = train_eeg + eeg[:20]
        extra_labels = train_labels + labels[:20]
        after = predict(extra_eeg, extra_labels, test_eeg)

        guesses = before + after
        for i in range(6):
            correct[i] += np.sum(guesses[i] == test_labels)
        count += len(test_labels)

    percentages = correct / count * 100
    rows.append([person, count] + list(percentages.round(1)))
    total_correct += correct
    total_trials += count

# Save each person's scores and the overall results
accuracy = total_correct / total_trials * 100
rows.append(["All", total_trials] + list(accuracy.round(1)))
with open(folder / "scores.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Participant", "Trials", "Logistic (%)", "MLP (%)", "CNN (%)",
                     "Logistic + 20 (%)", "MLP + 20 (%)", "CNN + 20 (%)"])
    writer.writerows(rows)

models = ["Logistic regression", "MLP", "CNN"]
no_practice = accuracy[:3]
with_practice = accuracy[3:]
print("Accuracy on", total_trials, "trials")
for i in range(3):
    before = round(no_practice[i], 1)
    after = round(with_practice[i], 1)
    print(f"{models[i]}  {before}% without calibration, {after}% with calibration")

x = np.arange(3)
fig, ax = plt.subplots(figsize=(8, 4.6))
blue = ax.bar(x - 0.18, no_practice, width=0.36, label="No calibration")
orange = ax.bar(x + 0.18, with_practice, width=0.36, label="20 calibration trials")
ax.bar_label(blue, fmt="%.1f%%", padding=3)
ax.bar_label(orange, fmt="%.1f%%", padding=3)
ax.set_xticks(x, models)
ax.set_ylim(0, 102)
ax.set_ylabel("Correct predictions (%)")
ax.set_title("Predicting imagined left vs. right hand movements", pad=12)
ax.legend(loc="upper center", ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(folder / "accuracy.png", dpi=160)
plt.show()
