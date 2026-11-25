"""
Option 3 (Fast CPU Baseline & Automatic ROI Cropper): Dual-Mode OpenCV CLI Entry Point.
Delegates directly to `separate_signature_stamp.py` so both filenames from the guide work identically.
"""

from separate_signature_stamp import (
    SeparationConfig,
    auto_detect_roi,
    detect_box_lines,
    route_separation_mode,
    separate_mode_a_color,
    separate_mode_b_monochrome,
    separate_layers,
    render_clean_layer,
    build_dashboard,
    main,
)

if __name__ == "__main__":
    main()
