"""
Abrir o stream do microfone em taxa fixa, aplicar VAD para 
cortar silêncio e entregar buffers limpos (além de um feedback
sonoro curto).
"""

import sounddevice
import numpy as np
import webrtcvad

