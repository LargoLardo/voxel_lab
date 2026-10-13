# Project context

For autoresearch/model improvement, read [AUTORESEARCH.md](AUTORESEARCH.md) first,
then the active campaign's `runs/<campaign>/CONTEXT.md` and `research.json`.
Current scope: a finished **16³ weeping-tree prototype**, preserving base growth
while improving gene shapes and live transitions. Run bounded, documented
experiments; do not weaken evaluation or base-retention gates to obtain a pass.

Use the existing virtual environment. Commit experiments before launching them
so their saved revision identifies the code used. Do not modify running workers'
code. Run the relevant pytest checks for code changes. The ordinary dashboard is
`python -m morphovoxel.ui` at http://localhost:8765.
