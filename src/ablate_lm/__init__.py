"""ablate_lm — train two LMs (one with a target redacted) and use the per-token
log-prob ratio as a controlled measure of how much any passage "sounds like" the
redacted target. Demo is built around Jerome Powell + FOMC transcripts, but the
pipeline is config-driven (see configs/powell.yaml).
"""

__version__ = "0.1.0"
