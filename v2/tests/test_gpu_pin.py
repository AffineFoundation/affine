"""The public v2 miner tip contains the live validator GPU code pin."""
from sn120_v2.gpu.plan import code_digest


def test_live_gpu_code_digest():
    assert code_digest() == "2f38961e9bdff064cf2c67ff67f8b7522a3f3d3148f620cf415d284458f721c4"
