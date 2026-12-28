Can EEG tell us which hand someone imagined moving?

Open accuracy.png for the main result. Open scores.csv for each person's scores.
The +20 columns include 20 additional practice trials from that session.

Each model learned from the first three sessions for one person at a time.
Both settings use trials 21 onward in sessions 4 and 5 for testing.
Logistic regression and the MLP used two frequency bands from three electrodes.
The CNN looked for patterns in four seconds of filtered EEG.

To rerun the analysis in this folder, use Python 3.12 and run

python3 -m pip install numpy scipy scikit-learn torch matplotlib
python3 eeg.py

The first run downloads about 480 MB. The script prints the scores and saves both files.

Recorded motor imagery data from Graz University of Technology, BCI Competition IV 2b
https://bnci-horizon-2020.eu/database/data-sets
https://doi.org/10.3389/fnins.2012.00055
