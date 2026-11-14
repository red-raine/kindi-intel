"""Developer tools that are not part of the Kindi inference engine.

Submodules are imported on demand: an eager import here runs every tool module on
`import tools.*`, which shadows `python -m tools.<mod>` and breaks that entry point.
"""
