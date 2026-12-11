"""Reference (golden-template) comparison inspection.

The test image is registered to a defect-free reference, the two are compared with
a tolerance for residual misalignment, and connected differences are reported as
defect candidates. Developed on DeepPCB (printed circuit boards, research use only)
because no public semiconductor reference/test pair dataset exists; the method is the
one die-to-die and die-to-database inspection uses.
"""
