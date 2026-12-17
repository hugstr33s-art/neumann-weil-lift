# Repository map

## Current release

The latest repository release is **v0.4.0**. The primary implementation is
[`weil_neumann_lift.py`](weil_neumann_lift.py); the release tag covers the
research/audit bundle.

## Where to look

| Path | Role |
| --- | --- |
| `weil_neumann_lift.py` | Primary spectral-lift implementation and CLI |
| `audits/` | Reproducible audits and benchmarks |
| `audits/history/` | Chronological Pass 92+ research scripts and result snapshots |
| `audits/senses/` | Versioned operator-sense implementations |
| `audits/legacy/` | Historical Watchmaker v6/v9 audit scripts |
| `docs/release_notes/` | Repository release notes |
| `USER_MANUAL.md` | User and API guide |
| `requirements.txt` | Python dependencies |

## Version cues

- Use the GitHub release tag and release notes as the repository-level version
  authority; the standalone implementation does not declare a package version.
- Audits named for Astrarium or Watchmaker versions are experiment integrations,
  not new versions of the Neumann-Weil lift.
