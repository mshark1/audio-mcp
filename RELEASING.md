# Releasing

1. Update `version` in `pyproject.toml`, `src/audio_mcp/__init__.py` and both places in `server.json` (a test checks
   they match), and move the `[Unreleased]` notes in
   `CHANGELOG.md` under the new version with today's date.
2. Make sure CI is green on `main`.
3. Create a GitHub release with tag `vX.Y.Z` from `main`. `.github/workflows/release.yml` then:
   1. checks that the commit is on `main` and that the tag matches the version, `server.json` and a `CHANGELOG.md`
      section;
   2. runs all of CI on that commit;
   3. publishes to PyPI the same files CI tested, after you approve the `pypi` deployment;
   4. installs the new version from PyPI and runs the smoke test;
   5. updates the listing in the official MCP Registry (`io.github.mshark1/audio-mcp`) using GitHub OIDC, with no
      secrets involved.

## If a release goes wrong

- **Before the PyPI step:** nothing was published. Delete the GitHub release and its tag, fix `main`, and release again.
- **After the PyPI step:** a version number can't be reused. If the release is broken, *yank* it on pypi.org
  (*Manage project → Releases → Options → Yank*): new installs skip it, and exact pins keep working. Then fix `main` and
  release the next patch version. Don't delete the release on PyPI.
- **Only the registry step failed:** re-run that job.

## One-time PyPI setup (trusted publishing, no tokens)

1. On pypi.org, go to *Your projects → Publishing → Add a new pending publisher*: project `audio-mcp`, owner/repo
   = this GitHub repo, workflow `release.yml`, environment `pypi`.
2. In the GitHub repo, go to *Settings → Environments → New environment* `pypi` (optionally require a reviewer).

To try a release first, publish to TestPyPI by adding `repository-url: https://test.pypi.org/legacy/` to the
publish step and registering the same pending publisher on test.pypi.org.
