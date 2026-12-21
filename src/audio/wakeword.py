"""
Rodar o loop leve de escuta até o score do weaver passar do 
limiar, aplicando cooldown/reset para não disparar duas vezes na 
mesma palavra.
"""

import openwakeword
import numpy as np