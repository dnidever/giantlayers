# Item 5b (2026-12-15): emergent flux of a fixed T(tau) structure with GL 0.2.1's own opacity sampling and transfer.
# Runs the CLI with --start <mod>; on the first radiation() call (start structure, hydrostatic pressures and radius from GL)
# it saves the surface flux spectrum and stops, so no iteration changes the structure.
import sys, numpy as np
from giantlayers.atmos import model as M
out = sys.argv.pop(1); orig = M.Atmosphere.radiation
def rad(self, *a, **k):
    orig(self, *a, **k)                       # first call sets the Eddington factors on this structure
    rt = orig(self, *a, **k)                  # second call on the same, unchanged structure
    sol = rt["sol"]; r = self.radius if self.s.spherical else None
    np.savez(out, lam=self.op.wavelengths, w=self.op.weights, H=sol["H_surface"], r_top=r[0] if r is not None else np.nan,
             r_ref=getattr(self, "radius_ref", np.nan), log_tau=np.log10(self.tau), T=self.T, Hsurf=rt["Hsurf"])
    raise SystemExit(0)
M.Atmosphere.radiation = rad
from giantlayers.atmos.cli import main
main()
