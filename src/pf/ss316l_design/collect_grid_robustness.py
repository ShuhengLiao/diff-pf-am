"""Collect endpoint seed and no-nucleation controls."""
import argparse

from src.pf.ss316l_design.grid_selection import collect_robustness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    rows = collect_robustness(args.output_dir)
    print(f"case_count={len(rows)}")
    print("status=complete")


if __name__ == "__main__":
    main()
