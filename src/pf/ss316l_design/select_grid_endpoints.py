"""Collect the atlas and rank eligible single-variable endpoint pairs."""
import argparse

from src.pf.ss316l_design.grid_selection import select_endpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = select_endpoints(args.output_dir)
    print(f"eligible_pair_count={result['eligible_pair_count']}")
    print(f"positive_programmability_found={result['positive_programmability_found']}")
    print(result["conclusion"])


if __name__ == "__main__":
    main()
