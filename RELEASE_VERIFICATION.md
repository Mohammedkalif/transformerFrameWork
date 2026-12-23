# Caliph 0.2.0 release verification

Verification date 23 December 2026. Distribution and Python import `caliphflow`.
The source and package inputs were verified at
[14dd3feb74a0a5747fc7f649ac78f7004fd13a05](https://github.com/Mohammedkalif/transformerFrameWork/commit/14dd3feb74a0a5747fc7f649ac78f7004fd13a05).
This report is maintained separately from the packaged files.

## Test results

All local runs used Manjaro Linux x86-64. Each row represents a separate run
of the same 190 cases.

| Python | PyTorch | Device | Passed | Failed | Skipped |
| --- | --- | --- | ---: | ---: | ---: |
| 3.10.13 | 2.13.0+cu130 | CPU and NVIDIA GeForce RTX 2050 | 190 | 0 | 0 |
| 3.10.13 | 2.10.0+cpu | CPU | 186 | 0 | 4 |
| 3.12.13 | 2.12.0+cpu | CPU | 186 | 0 | 4 |

The four CPU-only skips cover CUDA forward/backward, AMP checkpoint resume
and two cached position cases. They all passed with CUDA available. The
coverage run measured 91% of 1,803 statements with 160 missed. HTML output
was generated locally under `htmlcov/`. Ruff lint and format checks passed.

The two new standalone stack regressions failed on the original implementation.
They now confirm that factory mutation, changes to the caller’s nested settings
and changes to the public config view leave encoder and decoder execution intact.
The suite also checks cloning, intentional sharing, attention reference values,
masking, cache parity, optimizer accumulation, callbacks and checkpoint resume.

All four sample scripts completed. Logit shapes were [2,3] for classification,
[2,8,100] for language modeling, [2,5,120] for encoder–decoder prediction and
[2,10] for vision. Ten Python examples from the guides and README executed.
The character training CLI completed a short run and resumed for a second
epoch. Two existing Shakespeare exports and a legacy checkpoint produced
finite [1,4,65] logits. A tiny translation model generated both expected German
word sequences after training on those same pairs. The full Multi30K training
and held-out BLEU evaluation were skipped.

## Hosted checks

The [earlier run on main](https://github.com/Mohammedkalif/transformerFrameWork/actions/runs/50874036755)
failed at Ruff in both jobs. Local reproduction found two unused imports and
three undefined names across six diagnostics in the translation notebook.
The release commit fixes the imports and formatting.

Both jobs passed on the [release branch](https://github.com/Mohammedkalif/transformerFrameWork/actions/runs/51243174994).
GitHub reported Node.js 20 deprecation warnings for the checkout and Python setup
actions. Upgrading both actions to v6 resolved those warnings. The verified
release candidate is [6ada20e67222be1228c3648af0a23c66703f2750](https://github.com/Mohammedkalif/transformerFrameWork/commit/6ada20e67222be1228c3648af0a23c66703f2750).
The only change since the local package build was the workflow update.

The [final candidate workflow](https://github.com/Mohammedkalif/transformerFrameWork/actions/runs/51243720242)
completed successfully in 1 minute 19 seconds. Both Ubuntu jobs ran dependency
checks, Ruff, pytest with coverage, the four samples, package builds, strict
Twine validation and an installed-wheel smoke test outside the checkout.
The jobs paired Python 3.10 with PyTorch 2.10.0 and Python 3.12 with PyTorch 2.12.0.

## Distribution checks

The editable installation, isolated build and strict Twine checks passed.
The wheel contains 49 entries and the source archive contains 55 files. Both
include the MIT license and all 44 library files including py.typed. The
package files matched the source byte for byte. Datasets, training artifacts,
notebooks, development environments and credentials were excluded.

Fresh external environments installed the wheel on Python 3.10 and built
and installed the source archive on Python 3.12. Both passed pip check.
Isolated Python processes imported all 43 modules from site-packages and
verified version 0.2.0, model execution, backward propagation, an optimizer
update, generation, export and reload. Core installation worked without
matplotlib or SafeTensors. The development suite exercised both extras.
A separate wheel rebuilt from the source archive had identical member contents.

| Local release artifact in dist/caliphflow-0.2.0/ | SHA-256 |
| --- | --- |
| caliphflow-0.2.0-py3-none-any.whl | `d70328b8943a127a14738e078f16d5166e274fffb160e4ddd04910e715a335ae` |
| caliphflow-0.2.0.tar.gz | `0154aab6265b7877d1a451528eb598aed740b1256a0000999b19ce05e1647674` |

## Release checklist

- [x] Verify local CPU and CUDA suites, examples, distributions and clean installs.
- [x] Verify both hosted jobs on the release candidate.
- [ ] Obtain TestPyPI authorization, upload the listed files and verify the exact installed version with dependencies from trusted sources.
- [ ] Present the release summary and obtain explicit production approval.
- [ ] Publish the same verified files, check both default and pinned installs and inspect the rendered PyPI page.
- [ ] Tag the verified commit with the annotated v0.2.0 tag and attach both distributions and their checksums to a GitHub Release.

TestPyPI and production PyPI installation and metadata checks are pending.
The package name lookup on both indexes returned HTTP 404 at preparation time.
Availability can change before upload. Training is single-process, resumption
is limited to epoch boundaries, and beam search recomputes prefixes. See the
[limitations](docs/troubleshooting.md) and [migration guide](docs/serialization/migration.md).
