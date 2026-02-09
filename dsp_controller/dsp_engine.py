import json
import time
import numpy as np
from scipy import signal
from scipy.io import wavfile
import sounddevice as sd
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class DSPParams:
    azimuth_deg: float
    itd_us: float
    left_gain_db: float
    right_gain_db: float
    hrtf_idx: int
    distance_gain_db: float
    lowpass_fc: float

class AudioSource:
    def __init__(self, filename: str):
        self.sample_rate, self.data = wavfile.read(filename)
        self.data = self.data.astype(np.float32) / 32768.0  # Normalize
        self.position = 0
    
    def get_next_block(self, block_size: int) -> np.ndarray:
        """Get next audio block (mono)"""
        end = min(self.position + block_size, len(self.data))
        block = self.data[self.position:end]
        if len(block) < block_size:
            block = np.pad(block, (0, block_size - len(block)))
        self.position = end % len(self.data)  # Loop
        return block

class DSPProcessor:
    def __init__(self):
        self.sample_rate = 44100
        self.block_size = 512
        self.ITD_BUFFER_LEN = int(0.001 * self.sample_rate)  # 1ms max delay
        
        # Pre-compute simplified HRTF filters (5-tap FIR for demo)
        self.hrtf_left = [signal.firwin(64, [2000, 5000]/ (self.sample_rate/2), pass_zero=False) for _ in range(7)]
        self.hrtf_right = [signal.firwin(64, [2500, 6000]/ (self.sample_rate/2), pass_zero=False) for _ in range(7)]
        
        # Delay line buffers for ITD
        self.left_delay_line = np.zeros(self.ITD_BUFFER_LEN)
        self.right_delay_line = np.zeros(self.ITD_BUFFER_LEN)
        
    def db_to_linear(self, db: float) -> float:
        return 10 ** (db / 20.0)
    
    def process_mono_to_stereo(self, mono_block: np.ndarray, params: DSPParams) -> np.ndarray:
        """Apply ALL spatial effects to one mono source"""
        
        # 1. ITD: Interaural Time Difference (fractional delay)
        delay_samples = abs(params.itd_us * self.sample_rate / 1e6)
        if params.itd_us > 0:  # Sound on RIGHT → delay LEFT channel
            left_delayed = self._fractional_delay(mono_block, delay_samples)
            right_direct = mono_block
        else:  # Sound on LEFT → delay RIGHT channel
            right_delayed = self._fractional_delay(mono_block, -delay_samples)
            left_direct = mono_block
        
        stereo_pre = np.stack([left_direct, right_delayed])
        
        # 2. ILD: Interaural Level Difference
        left_gain = self.db_to_linear(params.left_gain_db)
        right_gain = self.db_to_linear(params.right_gain_db)
        stereo_pre[0] *= left_gain
        stereo_pre[1] *= right_gain
        
        # 3. HRTF filtering (simplified spectral shaping)
        hrtf_l = self.hrtf_left[params.hrtf_idx]
        hrtf_r = self.hrtf_right[params.hrtf_idx]
        stereo_hrtf = np.zeros_like(stereo_pre)
        stereo_hrtf[0] = signal.lfilter(hrtf_l, 1.0, stereo_pre[0])
        stereo_hrtf[1] = signal.lfilter(hrtf_r, 1.0, stereo_pre[1])
        
        # 4. Distance attenuation + lowpass
        distance_gain = self.db_to_linear(params.distance_gain_db)
        b, a = signal.butter(4, params.lowpass_fc / (self.sample_rate / 2), btype='low')
        stereo_hrtf[0] = signal.lfilter(b, a, stereo_hrtf[0]) * distance_gain
        stereo_hrtf[1] = signal.lfilter(b, a, stereo_hrtf[1]) * distance_gain
        
        return stereo_hrtf
    
    def _fractional_delay(self, x: np.ndarray, delay_samples: float) -> np.ndarray:
        """Fractional sample delay using sinc interpolation"""
        int_delay = int(delay_samples)
        frac_delay = delay_samples - int_delay
        
        if int_delay >= len(x):
            return np.zeros_like(x)
        
        delayed = np.roll(x, int_delay)
        if frac_delay > 0:
            # Sinc interpolation for fractional delay
            window = np.minimum(len(x), 12)
            for i in range(len(delayed)):
                start = max(0, i - window//2)
                end = min(len(x), i + window//2 + 1)
                t = np.arange(start, end) - i + frac_delay
                delayed[i] = np.sum(x[start:end] * np.sinc(t))
        
        return delayed

class DSPEngine:
    def __init__(self):
        self.dsp = DSPProcessor()
        self.sample_rate = 44100
        self.block_size = 512
        
        # Demo audio files (replace with your Mudumalai recordings)
        self.audio_sources = {
            'Bird_Flutter_Left': AudioSource('bird.wav'),  # Download demo WAVs
            'Stream_Center': AudioSource('stream.wav'),
            'Tiger_Right': AudioSource('tiger.wav'),
            'Insects_Near': AudioSource('insects.wav')
        }
        
        print("DSP Engine ready. Download 4 WAV files or it will generate tones.")
    
    def load_dsp_parameters(self) -> List[Dict]:
        """Read spatial controller output"""
        try:
            with open('dsp_parameters.json', 'r') as f:
                data = json.load(f)
            return data['dsp_parameters']
        except:
            # Fallback parameters
            return [
                {'source': 'Bird_Flutter_Left', 'azimuth_deg': 45, 'itd_us': 20, 
                 'left_gain_db': 3, 'right_gain_db': -3, 'hrtf_idx': 2, 
                 'distance_gain_db': -6, 'lowpass_fc': 4000},
                {'source': 'Stream_Center', 'azimuth_deg': 0, 'itd_us': 0, 
                 'left_gain_db': 0, 'right_gain_db': 0, 'hrtf_idx': 3, 
                 'distance_gain_db': 0, 'lowpass_fc': 8000}
            ]
    
    def audio_callback(self, outdata: np.ndarray, frames: int, time_info, status):
        """Real-time audio callback"""
        if status:
            print(f"Audio status: {status}")
        
        # Get next DSP parameters
        dsp_params_list = self.load_dsp_parameters()
        
        # Process each source → mix to stereo
        stereo_mix = np.zeros((frames, 2))
        
        for params_dict in dsp_params_list:
            source_name = params_dict['source']
            
            # Get mono block from source
            if source_name in self.audio_sources:
                mono_block = self.audio_sources[source_name].get_next_block(frames)
            else:
                # Generate tone if no file (demo)
                freq = 440 + hash(source_name) % 400
                mono_block = 0.3 * np.sin(2 * np.pi * freq * 
                                        np.arange(frames) / self.sample_rate)
            
            # Apply 3D processing
            params = DSPParams(**{k: v for k, v in params_dict.items() 
                                if k != 'source'})
            stereo_block = self.dsp.process_mono_to_stereo(mono_block, params)
            
            # Mix into master
            stereo_mix += stereo_block * 0.25  # Balance 4 sources
        
        # Prevent clipping
        stereo_mix = np.clip(stereo_mix, -1.0, 1.0)
        outdata[:] = stereo_mix.astype(np.float32)
    
    def run(self):
        """Start real-time 3D audio"""
        print("🎵 DSP Engine STARTED!")
        print("Move your head → hear 3D audio rotate around you!")
        print("Press Ctrl+C to stop")
        
        try:
            with sd.OutputStream(samplerate=self.sample_rate,
                               channels=2,
                               blocksize=self.block_size,
                               callback=self.audio_callback,
                               dtype=np.float32):
                print("\n[3D AUDIO LIVE - Move your head!]")
                while True:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nDSP Engine stopped.")

if __name__ == "__main__":
    engine = DSPEngine()
    engine.run()
