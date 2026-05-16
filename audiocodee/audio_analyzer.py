print("loading resources")
from librosa import load, get_duration, magphase, stft, time_to_frames
from librosa.feature import chroma_stft, tempo
from librosa.onset import onset_strength
import numpy as np
from scipy.linalg import norm, circulant
from scipy.stats import zscore, uniform
from typing import List
from statistics import mean
from pydub import AudioSegment
from faster_whisper import WhisperModel
import os

print("finished loading!")

class fullidentifier():

    major = np.asarray([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.asarray([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

    def __init__(self, audio):
        print("Analyzing audio rn...")
        self.audio = audio
        self.Y, self.SR = load(path=audio, sr=None, offset=45.0, duration=30)
        self.Audio_onset = onset_strength(y=self.Y, sr=self.SR)
        self.prior = uniform(30, 300)
        self.Audio_tempo = round(mean(tempo(onset_envelope=self.Audio_onset, sr=self.SR, aggregate=None)))
        self.S_full, self.phase = magphase(stft(y=self.Y))

    def Identify_Audio_Duration(self):
        print("just analying by now...")
        duration = get_duration(path=self.audio)
        print(f'Sampling: {self.SR} Hz\n', f'Audio duration: {duration:.2f}\n', f'Audio Tempo: {self.Audio_tempo}')
        return {
            "sampling_rate": self.SR,
            "duration": duration,
            "tempo": self.Audio_tempo
        }

    def audio_to_Text(self, model_size="tiny"):
        # Fixed: using WhisperModel instead of undefined 'whisper'
        print(f"Transcribing audio with {model_size} model...")
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = model.transcribe(self.audio, beam_size=1)
        text = " ".join([seg.text for seg in segments])
        print(text)
        return text

    def key_estimation(self, x: np.array) -> List[np.array]:
        zminior = zscore(self.minor)
        zmajor = zscore(self.major)
        xscore = zscore(x)

        minorzscore_norm = norm(zminior)
        majorzscore_norm = norm(zmajor)
        xnorm = norm(xscore)

        minorcirculant = circulant(zminior)
        majorcirculant = circulant(zmajor)

        coeffmajor = majorcirculant.T.dot(xscore) / (majorzscore_norm * xnorm)
        coeffminor = minorcirculant.T.dot(xscore) / (minorzscore_norm * xnorm)

        return coeffmajor, coeffminor

    def chromo(self):
        chromogram = chroma_stft(y=self.Y, sr=self.SR)
        mean_chroma = np.mean(chromogram, axis=1)
        chroma_to_key = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        coeffmajor, coeffminor = self.key_estimation(mean_chroma)

        argmaxmajor = np.argmax(coeffmajor)
        argmaxminor = np.argmax(coeffminor)

        estimated_key = None
        if coeffmajor[argmaxmajor] > coeffminor[argmaxminor]:
            estimated_key = f"{chroma_to_key[argmaxmajor]} Major"
        else:
            estimated_key = f"{chroma_to_key[argmaxminor]} Minor"
        print(estimated_key)
        return estimated_key
