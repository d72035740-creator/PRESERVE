# Synthetic dataset fixture

`scripts/data/fixture.py` constructs a tiny TUM-format archive with known camera intrinsics, an analytic plane, a raised patch, a missing-depth region and supplied synthetic poses. It also emits the archive checksum and review metadata. The automated suite exercises local-file acquisition, reference geometry, RGB-only export and the synthetic schedule on this fixture. The fixture is generated in a temporary directory during tests and belongs only to the fixture split.
