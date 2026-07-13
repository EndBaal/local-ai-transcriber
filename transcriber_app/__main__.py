import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Local AI Video Transcriber")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Import the GUI module and exit without opening a window.",
    )
    args = parser.parse_args()

    if args.self_test:
        from . import gui

        if not callable(gui.main):
            print("GUI entry point is not callable.")
            return 1
        print("GUI module loaded successfully.")
        return 0

    from .gui import main as gui_main

    gui_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
