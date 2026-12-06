# Releasing

Releases are published to PyPI by `.github/workflows/release.yml` when a version tag is pushed. The workflow uses
PyPI [trusted publishing](https://docs.pypi.org/trusted-publishers/): GitHub Actions gets a short-lived token from
PyPI over OIDC, so no API token is stored anywhere.

No clubhead weights are released yet, so a release publishes the format, the gate, the model machinery and the
interface only (`swingtrack track` exits 4 `model_not_released`). When weights are released they go up as a GitHub
release asset whose URL, size and SHA-256 are pinned in `src/swingtrack/data/models.json`, never in the wheel
(the same pattern as swingevents' `model-v*` releases).

## One-time setup

1. **GitHub environment.** In the repository: Settings, Environments, New environment, name it `pypi`. Add yourself
   under "Required reviewers" so every publish waits for an approval click, and optionally restrict deployment to
   tags matching `v*`.
2. **PyPI trusted publisher.** Before the first release the project does not exist on PyPI, so add a *pending*
   publisher: on pypi.org, Your account, Publishing, "Add a new pending publisher", with
   - PyPI project name: `swingtrack`
   - Owner: `m0ntydad0n`
   - Repository name: `swingtrack`
   - Workflow name: `release.yml`
   - Environment name: `pypi`

   After the first upload it becomes a normal publisher under the project's settings. A pending publisher does not
   reserve the name, so tag the first release soon after adding it.

## Each release

1. Update the version in both `pyproject.toml` (`version`) and `src/swingtrack/__init__.py` (`__version__`), and date
   the `CHANGELOG.md` section.
2. Check locally:

   ```sh
   ruff check . && ruff format --check .
   python -m build && python -m twine check --strict dist/*
   python -m venv /tmp/rel && /tmp/rel/bin/pip install "$(ls dist/*.whl)[test]"
   /tmp/rel/bin/python -m pytest -q tests
   ```

3. Commit, then tag and push:

   ```sh
   git tag -a v0.0.1 -m "swingtrack 0.0.1"
   git push origin main v0.0.1
   ```

4. The workflow checks that the tag (without the leading `v`) equals both version strings, builds the sdist and
   wheel, runs `twine check --strict`, checks no weights or media ended up in them, runs the tests against the
   built wheel, then waits for approval in the `pypi` environment and uploads with `pypa/gh-action-pypi-publish`.

Tags containing `-rc` (for example `v0.2.0-rc1`) do not trigger a publish. A version uploaded to PyPI can never be
uploaded again, even after deleting it, so a broken release needs a new version number.
