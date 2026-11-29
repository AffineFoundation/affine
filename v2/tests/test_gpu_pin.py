"""The public v2 miner tip contains the live validator GPU code pin."""
from sn120_v2.gpu.plan import code_digest


def test_live_gpu_code_digest():
    assert code_digest() == "cac896e4b4c825522e57cdaa15406052f35de4074f068c6eb240f16a8db12e0b"
