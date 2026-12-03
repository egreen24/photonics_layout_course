"""chipkit: layout-as-code and photonic design tools."""

import gdsfactory as gf

gf.gpdk.PDK.activate()  # gdsfactory needs an active PDK before any cell is built

__version__ = "0.1.0"