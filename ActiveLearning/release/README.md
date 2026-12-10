# Simplified Ideal-AL V1 source release

Release ID/tag: `simplified-ideal-al-v1`.

This folder publishes the reviewed M4/M4.5 inventory and offline-test tools.
It does not change or execute the AL algorithm. `release_files.json` is the
explicit source/validation whitelist, including itself. Outputs are not part
of that whitelist. Runtime/Preparation assets are transferred separately.

## Verify a tagged checkout (no SPICE/LLM/D0/AL/Batch)

Use the immutable tag and compare the peeled commit with the release report:

```bash
git clone <authenticated-repository-url> AG_simulation
cd AG_simulation
git checkout --detach simplified-ideal-al-v1
git rev-parse HEAD
git rev-parse 'simplified-ideal-al-v1^{commit}'
git tag --points-at HEAD
git status --short
python -B -m ActiveLearning.release.verify_source \
  --ref simplified-ideal-al-v1 --check-worktree \
  --output-dir /home/ubuntu/simplified_release_verification
```

Compare `source_manifest.json` SHA256 and `source_set_sha256` with the release
report. They are deterministic Git-blob identities, independent of host paths.
The checker reads committed/index content with Git plumbing and never changes
the index. `--check-worktree` additionally verifies actual required checkout
files against their clean-filtered Git identities. Only CRLF-to-LF differences
are accepted; other transformations fail closed. No package/provider imports.

Windows raw file SHA256 can differ from Git-blob SHA256 with autocrlf enabled.
Do not pass the canonical Git-blob manifest as a raw-byte preflight manifest
on a checkout whose bytes differ. Generate and review an M4-format manifest
against that actual Ubuntu checkout before creating job receipts:

```bash
python -B -m ActiveLearning.release.build_source_manifest \
  --output-dir /home/ubuntu/simplified_checkout_source_manifest
```

That raw manifest deliberately records host/Git-state evidence and need not
have the same manifest SHA256 as the canonical release manifest. Validate the
canonical release first; then bind the reviewed checkout-byte manifest SHA
and source-set fingerprint to the later explicit batch release identity.
Never update a golden manifest merely to bypass a mismatch.

## Repeat selected offline regression

With dependencies installed separately, and no credentials required:

```bash
python -B -m ActiveLearning.release.run_offline_tests \
  --output-dir /home/ubuntu/simplified_offline_regression
```

The existing M4.5 collection plus synthetic release-identity tests is used.
Temporary test data is created under the checkout and removed on completion;
this command does not run physical or external integration tests.

The source release contains neither a selected S001 job list nor approved
per-circuit configs, measured D0, candidate banks, production receipts,
provider environment files, ngspice binaries or experiment outputs. Existing
source/config examples are not server admission or physical authorization.

Git-source verification does not certify external packages, numerical/native
libraries or the actual Ubuntu execution environment. Those checks remain
separate preparation operations. No server deployment is performed here.
