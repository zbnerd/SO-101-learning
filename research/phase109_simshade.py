"""Optional fixed multi-camera MuJoCo mode for new diagnostic slots."""
from unittest.mock import patch
import phase109_sim as sim
from phase109_shaderun import worker


if __name__=='__main__':
    with patch.object(sim,'worker',worker):
        sim.run()
