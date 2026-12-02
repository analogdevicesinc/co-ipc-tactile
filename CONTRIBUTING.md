<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/src/static/logo/coipctactile_logo_tiny_dark.png">
  <img align="right" width="56" alt="CO-IPC-Tactile logo"
       src="docs/src/static/logo/coipctactile_logo_tiny.png">
</picture>

# Contributing

Open an issue to discuss a substantial change before submitting a pull request.
Keep changes focused and describe how they were verified.

## License and sign-off

ADI-authored material and new contributions are licensed under Apache-2.0.
Third-party material retains its own terms, as described in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Every contribution must include a Developer Certificate of Origin sign-off.
By signing off, you agree to the [Developer Certificate of Origin 1.1](https://developercertificate.org/)
and certify that you have the right to submit the contribution under its license.
Add the sign-off to each commit using:

```bash
git commit -s
```

This adds `Signed-off-by: Your Name <your-email>` to the commit message.
Maintainers must check sign-offs before accepting contributions.

## Development checks

Install the test tools and the package, then enable the hooks:

```bash
pip install -r requirements-ci.txt
pip install -e .
pre-commit install
```

```bash
pre-commit run --all-files
pytest tests/ --cov=src --cov-report=term-missing
```

The unit tests mock Isaac Sim, Isaac Lab and LibUIPC, so they run without launching
Isaac Sim. Changes to sensing, contacts or the demo scene must also pass the checks in
[demo/README.md](demo/README.md), which need the full
[installation](docs/src/INSTALL.md).

New source files start with the Apache-2.0 header used in the existing files.

## Licensing documents

[LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) at the
repository root are the canonical license and attribution files. Preserve existing
third-party copyright notices and license terms when modifying adapted material, such
as the robot asset in `demo/assets/`.

Publish the final approved SBOM and licensing collateral as release attachments.
Keep generated documents unchanged; do not substitute dependency listings for
the release SBOM.

## Documentation changes

The documentation sources are in `docs/src`. Build the HTML before review:

```bash
pip install sphinx myst-parser \
    https://github.com/analogdevicesinc/doctools/releases/download/latest/adi-doctools.tar.gz
sphinx-apidoc --implicit-namespaces -o docs/src/api src/adi_sensors --separate --force
sphinx-build -b html docs/src docs/html
```
