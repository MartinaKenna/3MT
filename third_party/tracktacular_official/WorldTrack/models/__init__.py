from models.segnet import Segnet
from models.mvdet import MVDet
from models.liftnet import Liftnet
try:
    # Local change, not upstream: bevformernet needs mmcv's CUDA ops, which this
    # project does not install (only mvdet is used here). Keep the import
    # optional so the rest of the package stays usable without mmcv.
    from models.bevformernet import Bevformernet
except ImportError:
    Bevformernet = None
