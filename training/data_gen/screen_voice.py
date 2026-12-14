"""DSP (Praat) screen for residual human voice in external NON-speech audio (RULES.md: no external audio with a human
voice, incl. background babble). No learned model is used.

Per file (16 kHz bank, 25 ms frames): Praat autocorrelation pitch 75-500 Hz. A file is FLAGGED (excluded) when
  voiced_frac > 0.10 and the voiced F0 median is 80-400 Hz and F0 moves like intonation (std > 1.5 semitones)
or when voiced_frac > 0.30 with median 80-400 Hz (sustained voice-like periodicity). Tonal technical sounds (DTMF, dial
tones, alarms) may be flagged too; erring on exclusion is intended.

  python training/data_gen/screen_voice.py data/cache/ext_noise   -> data/cache/ext_noise_voice_screen.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from add26.data.bank import Bank  # noqa: E402

PREFIX = sys.argv[1]


def stats(i):
    b = Bank(PREFIX)
    x = b.get(i).astype(np.float64)
    try:
        p = parselmouth.Sound(x, 16000).to_pitch_ac(time_step=0.025, pitch_floor=75, pitch_ceiling=500)
    except parselmouth.PraatError:  # clip too short for a 75 Hz window (< ~40 ms): cannot hold speech
        return dict(voiced_frac=0.0, f0_median=0.0, f0_std_st=0.0, flagged=False)
    f = p.selected_array["frequency"]
    v = f[f > 0]
    vf = len(v) / max(len(f), 1)
    med = float(np.median(v)) if len(v) else 0.0
    sd = float(np.std(12 * np.log2(v / med))) if len(v) > 5 else 0.0
    flag = (80 <= med <= 400) and ((vf > 0.10 and sd > 1.5) or vf > 0.30)
    return dict(voiced_frac=vf, f0_median=med, f0_std_st=sd, flagged=flag)


if __name__ == "__main__":
    meta = pd.read_csv(f"{PREFIX}_meta.csv")
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(stats, range(len(meta)), chunksize=8))
    out = pd.concat([meta, pd.DataFrame(res)], axis=1)
    out.to_csv(f"{PREFIX}_voice_screen.csv", index=False)
    print(out.groupby("kind").flagged.agg(["sum", "size"]))
