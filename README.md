# Frequency Leakage, Noise Studies, and Pulsar Analysis Toolkit

This repository contains code, analysis scripts, and notebooks for studying
frequency leakage effects, white-noise implementation, and pulsar-based SNR
evaluations. It also includes a PDF deriving a custom frequency-leakage window
function.

---

## Repository Structure

### **1. Domcke/**
This folder contains code and reproduced results from the study *2508.21131*.

- The runs currently use **70** and **120** pulsars.
- To increase or decrease this number, edit: 
```

Domcke.py  (line 406)
NN_pulsars = [<desired_numbers>]

````
Adjust the value according to the computing resources available on your machine.

---

### **2. WhiteNoise/**
Implements white-noise injections on the baseline scenario *2508.21131*.

- **GlobalNoise.py** introduces adjustable white noise.
- Change the coefficient on **line 617** to set the noise fraction
  (e.g., `0.5` = 50% noise).
- **WhiteNoisePlots.ipynb** visualizes and analyzes SNR under different noise
levels.
- **CorrelationPlotNoise.ipynb** studies the impact of white noise on the
Hellings–Downs (HD) correlation curve.

---

### **3. Frq_Leakage_Analysis/**
Contains code and data for studying SNR across multiple integration frequencies.

- Each subfolder contains code and generated datasets for different frequency ranges.
- **LeakAnalysisPlot.ipynb** plots SNR for visual comparison.
- **FrequencyLeakageDerivationLatex.pdf** – Mathematical derivation of the window function.

#### **3.1 Freq_Leak_Window_Func/**
This subfolder includes the implementation of the new frequency-leakage window function:

- **FreqLeakage.py** – Python implementation of the window function.

---

## Requirements

Typical requirements include:

- Python 3.8+
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook
