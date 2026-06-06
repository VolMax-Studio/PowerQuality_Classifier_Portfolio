import numpy as np
import pandas as pd
import glob
import os
import pywt
from scipy.fft import fft, fftfreq
import warnings

# Ignorisati manja upozorenja pri FFT racunanju
warnings.filterwarnings('ignore')

RAW_DATA_DIR = "data/raw/*.csv"
OUTPUT_FILE = "data/power_quality_fault_dataset.csv"
SAMPLING_RATE = 5000 # SEED je sniman na 5kHz

def calculate_thd(signal, fs=SAMPLING_RATE):
    """Računa Total Harmonic Distortion (THD) preko FFT-a."""
    N = len(signal)
    if N == 0:
        return 0
        
    yf = fft(signal)
    xf = fftfreq(N, 1/fs)[:N//2]
    power = 2.0/N * np.abs(yf[0:N//2])
    
    # Fundamentalna frekvencija je 50Hz (SEED dataset)
    idx_50 = np.argmin(np.abs(xf - 50))
    fundamental_amp = power[idx_50]
    
    if fundamental_amp < 1e-5:
        return 0
        
    # Snaga harmonika (umnosci od 50Hz, npr. 100, 150, 200... do 40. harmonika)
    harmonic_amps = []
    for h in range(2, 40): 
        idx_h = np.argmin(np.abs(xf - h*50))
        harmonic_amps.append(power[idx_h])
        
    thd = np.sqrt(np.sum(np.array(harmonic_amps)**2)) / fundamental_amp
    return thd

def extract_features_from_signal(signal, label):
    """Pretvara 1000 sirovih tacaka napona u smislene inzenjerske feature."""
    # 1. Osnovne Time-Domain metrike
    rms = np.sqrt(np.mean(signal**2))
    peak = np.max(np.abs(signal))
    
    # 2. Frequency-Domain (THD)
    thd = calculate_thd(signal)
    
    # 3. Wavelet-Domain (sjajno za detekciju tranzijenata i notch-eva)
    # Koristimo Daubechies 4 wavelet, nivo 4
    coeffs = pywt.wavedec(signal, 'db4', level=4)
    # Energija visokofrekventnih (detail) koeficijenata
    dwt_energy = sum([np.sum(c**2) for c in coeffs[1:]])
    
    return {
        'RMS_Voltage': rms,
        'Peak_Voltage': peak,
        'THD': thd,
        'DWT_Energy': dwt_energy,
        'Fault_Type': label
    }

def main():
    print("Započinjem ekstrakciju fizikalnih parametara iz sirovih signala...")
    all_files = glob.glob(RAW_DATA_DIR)
    
    if not all_files:
        print(f"GRESKA: Nema CSV fajlova u {RAW_DATA_DIR}")
        print("Uputstvo: Prekopiraj sve CSV fajlove (Sag.csv, Swell.csv...) u data/raw/ folder!")
        return
        
    dataset_rows = []
    
    for file_path in all_files:
        # Ime fajla bez .csv postaje Labela (npr. Sag_with_Harmonics)
        label = os.path.basename(file_path).replace('.csv', '')
        print(f"Obradujem klasu: {label}...")
        
        try:
            # Svaki red u CSV-u je jedan signal (npr. 1000 kolona)
            df = pd.read_csv(file_path, header=None)
            
            for index, row in df.iterrows():
                signal = row.values.astype(float)
                features = extract_features_from_signal(signal, label)
                dataset_rows.append(features)
                
        except Exception as e:
            print(f"Greška pri čitanju {file_path}: {e}")
            
    # Pravimo konacni DataFrame
    final_df = pd.DataFrame(dataset_rows)
    final_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nUSPESNO! Kreiran dataset: {OUTPUT_FILE}")
    print(f"Ukupno obradeno signala: {len(final_df)}")
    print("Sada mozes da pokrenes: python train.py")

if __name__ == "__main__":
    main()
