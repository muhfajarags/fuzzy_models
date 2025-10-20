# Public API for fuzzy_models
from .PFCM import PFCM, pfcm  # Class-based and legacy function interface
from .EKM import EKM, MiniBatchEKM    
from .FCM import FCM                   
from .PCM import PCM                   
from .MEFC import MEFC                 
from .csiFCM import csiFCM             
from .C_PCM import C_PCM              
from .siibFCM import siibFCM          
from .FWPCM import FWPCM              
from .iFCM import iFCM               
from .EM_iFCM import EM_iFCM         
from .vFCM import vFCM               

__all__ = [
    "PFCM", "pfcm",  # PFCM with both interfaces
    "EKM", "MiniBatchEKM", 
    "FCM", "PCM", "MEFC", 
    "csiFCM", "C_PCM", "siibFCM", 
    "FWPCM", "iFCM", "EM_iFCM", "vFCM"
]
__version__ = "0.1.0"
