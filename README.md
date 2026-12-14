# Neural Analysis Helpers

A small Python module for analysing two-photon calcium imaging data processed with [Suite2p](https://github.com/MouseLand/suite2p): loading and z-scoring fluorescence traces, aligning activity to stimuli, and measuring how individual neurons correlate with the population.

I built it during my MRes at UCL to replace repetitive notebook code with reusable functions.

## Install

```bash
git clone https://github.com/Maciej1407/Neural-Helper-Funcs.git
cd Neural-Helper-Funcs
pip install -r requirements.txt
```

Then import it from the same folder, or add the folder to your `PYTHONPATH`.

## Quick start

```python
import neural_analysis_helpers as nah

# Load traces, keep Suite2p-accepted cells and z-score them
frame_t, stimIDs, StimOn, StimOff, F, cells, cells_df, cells_z = nah.load_data("Data/")

# Plot a few neurons against the stimulus periods
nah.plot_neuronal_activity(frame_t, cells_z, StimOn, StimOff, neurons_to_plot=3)

# Cross-correlate each neuron with the population average
# (expects frames × neurons; lags are returned in seconds)
pop_avg = cells_z.mean(axis=0)
corr, lags = nah.get_correlation_arrays(pop_avg, cells_z.T)
```

## Expected data layout

`load_data()` reads one recording from a folder laid out like this:

```text
Data/
├── frameTimes.csv
├── stimIDs.csv
├── stimOnsetTimes.csv
├── stimOffsetTimes.csv
└── Suite2p/plane0/
    ├── F.npy          # fluorescence traces (neurons × frames)
    └── iscell.npy     # Suite2p cell classification
```

The data itself isn't included in this repository.

## Functions

| Area | Function | What it does |
|---|---|---|
| **Loading** | `load_data` | Load a recording, keep accepted cells and z-score each trace. |
| **Pre-processing** | `normalize_pcnt_act` | Scale each neuron to a percentage of its maximum activity. |
| | `filter_stimuli` | Keep stimuli that fall inside a time window. |
| **Segmentation** | `segment_data` | Cut activity into windows around each stimulus. |
| | `segment_data_2` | Cut windows from before a stimulus up to just before the next one. |
| | `segment_data_multiple_stimuli` | Cut windows spanning several stimuli. |
| | `sum_segmented_data` | Sum activity across neurons for each segment. |
| **Correlation** | `get_correlation_arrays` | Cross-correlate each neuron with the population average. |
| | `compute_corr_matrix` | Cross-correlation matrix over a lag range, optionally excluding each neuron's own contribution. |
| | `calculate_correlation_matrices` | Correlation matrices for two halves of a recording. |
| | `calculate_com` | Centre of mass of each neuron's correlation over lag. |
| | `create_correlation_dataframe` | Flatten correlation matrices into a DataFrame. |
| | `exponential_decay` | Exponential decay model, `a·exp(−b·t) + c`. |
| **Plotting** (Plotly) | `plot_neuronal_activity` | Random neurons over time, with stimulus periods shaded. |
| | `plot_individual_avg` | Individual neurons alongside the population average or sum. |
| | `plot_neuronal_activity_avg_sum` | Population average or sum with stimulus markers. |
| | `plot_segmented_neuron_activity` | Activity of individual neurons within segments. |
| | `plot_correlation_distributions` | Box and violin plots of correlation coefficients. |
| | `plot_com_comparison` | Compare centre-of-mass values between two halves of a recording. |

## Licence

[MIT](LICENSE)
