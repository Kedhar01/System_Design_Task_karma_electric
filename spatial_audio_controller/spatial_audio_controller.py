import json
import time
import math
import numpy as np
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ListenerState:
    x: float
    y: float  
    theta: float  # degrees
    distance_proxy: float
    confidence: float
    fps: float

@dataclass
class SoundSource:
    name: str
    world_x: float      # meters in virtual Mudumalai
    world_y: float
    distance: float     # meters (nominal / max)
    audio_file: str

@dataclass
class DSPParameters:
    azimuth_deg: float
    itdt_us: float      # interaural time difference (microseconds)
    left_gain_db: float
    right_gain_db: float
    hrtf_index: int     # simplified HRTF selection
    distance_gain_db: float
    lowpass_fc: float   # Hz (for distance attenuation)

class MudumalaiScene:
    """Pre-defined sound sources in Mudumalai National Park"""
    def __init__(self):
        self.sources: List[SoundSource] = [
            SoundSource(
                name="Bird_Flutter_Left",
                world_x=-8.0,
                world_y=15.0,
                distance=18.0,
                audio_file="bird_flutter.wav"
            ),
            SoundSource(
                name="Stream_Center",
                world_x=0.0,
                world_y=12.0,
                distance=12.0,
                audio_file="stream.wav"
            ),
            SoundSource(
                name="Tiger_Right",
                world_x=10.0,
                world_y=20.0,
                distance=25.0,
                audio_file="tiger_growl.wav"
            ),
            SoundSource(
                name="Insects_Near",
                world_x=0.0,
                world_y=-2.0,
                distance=2.0,
                audio_file="insects.wav"
            ),
        ]

    def get_sources(self) -> List[SoundSource]:
        return self.sources


class SpatialAudioController:
    def __init__(self):
        self.scene = MudumalaiScene()
        self.HEAD_RADIUS_M = 0.09      # Average head radius
        self.SPEED_SOUND_MPS = 343     # Speed of sound
        self.LISTENER_ROOM_POS = (0.0, 1.5)  # Assume listener centered
        
        # Simplified HRTF table (azimuth → filter index)
        self.hrtf_table = [-30, -20, -10, 0, 10, 20, 30]  # degrees
        
    def load_listener_state(self) -> ListenerState:
        """Load latest face tracking output"""
        try:
            with open('spatial_audio_controller/input.json', 'r') as f:
                data = json.load(f)
            return ListenerState(
                x=data['x'] / 100.0,      # Scale pixels → meters
                y=data['y'] / 100.0,      
                theta=np.radians(data['theta']),  # degrees → radians
                distance_proxy=data['distance_proxy'],
                confidence=data['confidence'],
                fps=data['fps']
            )
        except:
            # Fallback if no tracking data
            return ListenerState(0.0, 1.5, 0.0, 10000, 0.0, 30.0)
    
    def compute_relative_geometry(self, source: SoundSource, 
                                listener: ListenerState) -> tuple:
        """Compute source azimuth + distance relative to listener"""
        # Listener position in world coordinates
        lx, ly = self.LISTENER_ROOM_POS
        
        # Relative position
        dx = source.world_x - lx
        dy = source.world_y - ly
        
        # Distance
        distance = math.sqrt(dx*dx + dy*dy)
        
        # Azimuth relative to listener head direction
        azimuth_rad = math.atan2(dx, dy) - listener.theta
        azimuth_deg = np.degrees(azimuth_rad)
        azimuth_deg = (azimuth_deg + 180) % 360 - 180  # -180 to +180
        
        return azimuth_deg, distance
    
    def azimuth_to_dsp_params(self, azimuth_deg: float, distance: float) -> DSPParameters:
        """Convert geometry → actual DSP settings"""
        
        # 1. Interaural Time Difference (ITD)
        itdt_us = (self.HEAD_RADIUS_M * math.sin(np.radians(azimuth_deg)) 
                  / self.SPEED_SOUND_MPS) * 1e6  # microseconds
        
        # 2. Interaural Level Difference (ILD) - simplified
        il_ratio = math.sin(np.radians(azimuth_deg))
        left_gain_db = max(-20, 6 * il_ratio)
        right_gain_db = max(-20, -6 * il_ratio)
        
        # 3. HRTF selection (pick closest azimuth)
        hrtf_idx = min(range(len(self.hrtf_table)), 
                      key=lambda i: abs(self.hrtf_table[i] - azimuth_deg))
        
        # 4. Distance attenuation + air absorption
        distance_gain_db = -20 * math.log10(max(1.0, distance / 10.0))
        lowpass_fc = max(2000, 20000 * (1 / max(1.0, distance / 5.0)))  # Hz
        
        return DSPParameters(
            azimuth_deg=azimuth_deg,
            itdt_us=itdt_us,
            left_gain_db=left_gain_db,
            right_gain_db=right_gain_db,
            hrtf_index=hrtf_idx,
            distance_gain_db=distance_gain_db,
            lowpass_fc=lowpass_fc
        )
    
    def run(self):
        """Main real-time loop"""
        print("Spatial Audio Controller started...")
        print("Reading /tmp/listener_state.json → Writing /tmp/dsp_parameters.json")
        
        while True:
            try:
                listener = self.load_listener_state()
                
                # Process each sound source
                dsp_outputs = []
                for source in self.scene.get_sources():
                    azimuth_deg, distance = self.compute_relative_geometry(source, listener)
                    dsp_params = self.azimuth_to_dsp_params(azimuth_deg, distance)
                    
                    dsp_outputs.append({
                        'source': source.name,
                        'azimuth_deg': dsp_params.azimuth_deg,
                        'itd_us': dsp_params.itdt_us,
                        'left_gain_db': dsp_params.left_gain_db,
                        'right_gain_db': dsp_params.right_gain_db,
                        'hrtf_idx': dsp_params.hrtf_index,
                        'distance_gain_db': dsp_params.distance_gain_db,
                        'lowpass_fc': dsp_params.lowpass_fc
                    })
                
                # Write DSP parameters for your audio engine!
                output = {
                    'timestamp': time.time(),
                    'listener': {
                        'x': listener.x, 'y': listener.y, 'theta_deg': np.degrees(listener.theta),
                        'confidence': listener.confidence
                    },
                    'dsp_parameters': dsp_outputs
                }
                
                with open('/tmp/dsp_parameters.json', 'w') as f:
                    json.dump(output, f, indent=2)
                
                # Console feedback (for demo)
                print(f"\rθ={np.degrees(listener.theta):+6.1f}° | "
                      f"Bird:{dsp_outputs[0]['azimuth_deg']:+5.0f}° {dsp_outputs[0]['itd_us']:+5.1f}μs | "
                      f"Tiger:{dsp_outputs[2]['azimuth_deg']:+5.0f}° {dsp_outputs[2]['distance_gain_db']:+4.1f}dB | "
                      f"conf:{listener.confidence:.2f}",
                      end='')
                
                time.sleep(1/60)  # 60Hz update rate
                
            except KeyboardInterrupt:
                print("\nController stopped.")
                break
            except Exception as e:
                print(f"\nError: {e}")
                time.sleep(0.1)

if __name__ == "__main__":
    controller = SpatialAudioController()
    controller.run()
