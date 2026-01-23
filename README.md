# eda-ng

Small experiments around electronically steered arrays on a drone platform. The core logic lives in `py/drone.py`, and the exploratory visuals/animations are in `notebooks/test.ipynb`.

## What's here
- `py/drone.py`: simple antenna element and drone/trajectory helpers (beamforming, power grid computation, circular paths).
- `notebooks/test.ipynb`: builds an antenna layout, optimizes toward a target, plots power grids, and animates a circular flight.

## Quick start
1) Create/activate a Python 3.10+ environment.
2) Install deps: `pip install numpy scipy matplotlib`.
3) Run the notebook: `jupyter notebook notebooks/test.ipynb` (or open directly in VS Code).

## Minimal usage example
```python
import numpy as np
from drone import AntennaElement, Drone

antennas = [
	AntennaElement(position=np.array([0, -0.2, 0]), orientation=np.eye(3)),
	AntennaElement(position=np.array([0,  0.2, 0]), orientation=np.eye(3)),
]

drone = Drone(antennas)
target = AntennaElement(position=np.array([10, 0, 0]), orientation=np.eye(3))
drone.optimize_coupling(target)
print("Power at target:", drone.get_power(target))
```

## Notebook outputs
- Static plots of antenna layout and received power grid.
- `circle.mp4` animation showing the drone flying a circular path while retargeting the beam.

## License
See `LICENSE` for details.
