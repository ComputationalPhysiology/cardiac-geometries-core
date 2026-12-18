# # Slab
#
# A rectangular block, for example for tissue-level simulations. The faces are marked X0, X1,
# Y0, Y1, Z0 and Z1, and the volume MYOCARDIUM.

# + tags=["remove-cell"]
import cardiac_geometries_core as cgc
from gallery_helpers import CASES_3D, show_row

# -

# ## `slab`
#
# ```python
# cardiac_geometries_core.slab("slab.msh", lx=20, ly=7, lz=3, dx=1.0, cell_type="hexahedron")
# ```
#
# ```bash
# geo slab slab.msh --lx 20 --ly 7 --lz 3 --dx 1.0 --cell-type hex
# ```

# + tags=["remove-input"]
show_row(cgc.slab, CASES_3D, lx=20.0, ly=7.0, lz=3.0, dx=2.0)
