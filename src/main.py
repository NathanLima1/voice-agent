"""
máquina de estados Idle -> Listening -> Executing
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.brain.schemas import Settings, load_settings


def configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agente de voz Weaver")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/settings.yaml"),
        help="Caminho para o YAML principal",
    )
    parser.add_argument(
        "--local-config",
        type=Path,
        default=Path("config/settings.local.yaml"),
        help="Override local opcional (não versionado)",
    )
    parser.add_argument("--ptt", action="store_true", help="Modo push-to-talk")
    return parser


def wire_dependencies(settings: Settings):
    return settings


def main() -> None:
    args = build_parser().parse_args()
    settings = load_settings(path=args.config, override_path=args.local_config)
    configure_logging(settings.agent.log_level)

    logger = logging.getLogger("weaver.main")
    logger.info(
        "Configuração validada: wake=%s stt=%s/%s",
        settings.agent.name,
        settings.stt.engine,
        settings.stt.model_size,
    )

    wire_dependencies(settings)
    if args.ptt:
        logger.info("Modo PTT selecionado; pronto para conectar o loop de áudio.")


if __name__ == "__main__":
    main()