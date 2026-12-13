"""Фабрики ASGI-приложения для uvicorn (`factory=True`): каждый процесс создаёт своё."""

from __future__ import annotations

from fastapi import FastAPI

from dd_verifier.service.app import create_app


def api_app() -> FastAPI:
    """Только API: прогоны выполняют отдельные процессы воркеров."""
    return create_app(embedded_worker=False)


def all_app() -> FastAPI:
    """API и встроенный воркер в одном процессе (разработка, демонстрация)."""
    return create_app(embedded_worker=True)
