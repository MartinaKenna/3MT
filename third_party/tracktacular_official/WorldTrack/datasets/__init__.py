from .pedestrian_datamodule import PedestrianDataModule
try:
    # Local change, not upstream: this repo clone's tree does not include
    # v2x_datamodule.py/tum_traffic_datamodule.py despite __init__.py
    # referencing them (upstream repo inconsistency, not a local clone issue --
    # `ls datasets/` confirms both files are simply absent). Not needed here
    # (only PedestrianDataModule/Wildtrack is used), kept optional so the
    # package stays importable.
    from .synthehicle_datamodule import SynthehicleDataModule
except ImportError:
    SynthehicleDataModule = None
try:
    from .v2x_datamodule import V2XDataModule
except ImportError:
    V2XDataModule = None
try:
    from .tum_traffic_datamodule import TUMTrafDataModule
except ImportError:
    TUMTrafDataModule = None
