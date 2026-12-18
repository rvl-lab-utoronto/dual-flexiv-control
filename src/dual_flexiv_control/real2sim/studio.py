"""Query the calibrated virtual Rizon models without starting a robot session."""

import argparse
import json

from ..interfaces.flexiv.studio_service import model_router
from ..policy.flexiv_model import FlexivModel


def studio_model():
    """Read-only FlexivModel for offline tools. Supply q explicitly, in radians."""
    sides = ("left", "right")
    return FlexivModel(sides, None, model_router(sides))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("--q", type=float, nargs=7, help="joint positions in radians, omit to list links")
    parser.add_argument("--dq", type=float, nargs=7, help="joint speeds in rad/s")
    parser.add_argument("--link", default="flange")
    parser.add_argument("--fields", nargs="+", default=["g", "c", "M", "C", "J", "dJ"])
    args = parser.parse_args()
    model = studio_model()
    try:
        if args.q is None:
            if args.dq is not None:
                parser.error("--dq requires --q")
            values = {"link_names": model.link_names(args.side)}
        else:
            values = model.evaluate(args.side, args.q, args.dq, fields=args.fields, link=args.link)
            values = {key: value.tolist() for key, value in values.items()}
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"backend": "flexiv_studio", "side": args.side, **values}, allow_nan=False))


if __name__ == "__main__":
    main()
