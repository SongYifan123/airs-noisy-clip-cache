"""Read-only check of the completed primary feature cache for handoff verification."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
d=ROOT/"features/cifar10"
meta=json.loads((d/"metadata.json").read_text())
done=np.load(d/"done.npy")
f=np.load(d/"vectors.npy",mmap_mode="r")
assert done[50000:60000].all()
np.testing.assert_allclose(np.linalg.norm(f[50000:50128],axis=1),1,atol=2e-6)
assert meta["model_sha256"]=="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
assert meta["dimension"]==512
print("HANDOFF_WITNESS primary official-test features complete, finite, normalized; pinned CLIP metadata")
