import argparse
import json
from pathlib import Path

from insight_agent.database.demo import check_database, create_database


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or check the synth-v1 demo database.")
    default_path = Path(__file__).resolve().parents[1] / "data" / "local" / "synth-v1.duckdb"
    parser.add_argument("--output", type=Path, default=default_path)
    parser.add_argument("--check", action="store_true", help="Check an existing file in read-only mode.")
    args = parser.parse_args()

    try:
        summary = check_database(args.output) if args.check else create_database(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, ensure_ascii=False, default=str, indent=2))


if __name__ == "__main__":
    main()
