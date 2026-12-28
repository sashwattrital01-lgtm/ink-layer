"""CLI entry point: python -m engine.build

Runs repeatable data loading, training, and export of artifacts.
Used by the audit script and for offline reproducible results.
"""

import sys

from . import analyze, catalog


def main():
    """Build pipeline entry point."""
    print("Ink Layer build pipeline")
    print(f"Catalog: {catalog['title']}")
    print(f"Description: {catalog['description']}")

    # Run analysis with defaults
    result = analyze({})
    print(f"Metrics: {[m['label'] for m in result['metrics']]}")
    print(f"Chart points: {len(result['chart']['points'])}")
    print(f"Rows: {len(result['rows'])}")
    print(f"Note: {result['note']}")

    # Print extra info
    for k, v in result["extra"].items():
        print(f"  extra.{k} = {v}")

    return 0

if __name__ == "__main__":
    sys.exit(main())