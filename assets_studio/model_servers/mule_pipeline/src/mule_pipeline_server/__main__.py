import argparse

from model_server_sdk import serve
from mule_pipeline_server.server import MulePipelineServer

DEFAULT_PORT = 9140


def _make_server(_: argparse.Namespace) -> MulePipelineServer:
    return MulePipelineServer()


def main() -> None:
    serve(
        _make_server,
        default_port=DEFAULT_PORT,
        description="Mule four-view pipeline: concept views to a game mesh.",
    )


if __name__ == "__main__":
    main()
