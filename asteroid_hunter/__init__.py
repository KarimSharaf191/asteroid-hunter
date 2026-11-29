"""asteroid-hunter: find faint, unknown asteroids in survey images.

Exposures are difference-imaged against a deep reference, shifted along a grid
of trial velocities and stacked (on GPU when available), so movers too faint
for any single frame build up signal. A small CNN then vets the candidates
against noise peaks, subtraction residuals and cosmic-ray alignments.

Modules:
    synthetic  -- synthetic image sequences with injected movers
    detect     -- difference imaging, PSF matched filter, shift-and-stack search
    vetting    -- CNN vetting of shift-and-stack candidates
    evaluate   -- injection-recovery benchmarking
    report     -- ADES PSV astrometry reports for the Minor Planet Center
    archive    -- ZTF download and SkyBoT known-object checks (not yet run live)
"""
