#!/usr/bin/env python3
"""Generate diagnostic plots for a test run."""
import sys
from persona.validation import load_and_plot_all

if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "test_results/baseline_v2_30s"
    print(f"Generating plots for {output_dir}...")
    load_and_plot_all(output_dir)
    print("✓ All plots generated successfully")
