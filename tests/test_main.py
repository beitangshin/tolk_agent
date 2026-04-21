from tolk_agent.main import build_parser


def test_main_parser_accepts_multiple_images() -> None:
    parser = build_parser()
    args = parser.parse_args(["a.png", "b.jpg", "--bundle-name", "batch"])

    assert args.images == ["a.png", "b.jpg"]
    assert args.bundle_name == "batch"
