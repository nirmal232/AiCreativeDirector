"""Tests for the main application entry point."""

from fastapi import FastAPI


class TestMainModule:
    def test_app_is_importable(self):
        from src.main import app

        assert isinstance(app, FastAPI)

    def test_app_has_expected_title(self):
        from src.main import app

        assert app.title == "AI Creative Director API"

    def test_app_has_routes_registered(self):
        from src.main import app

        route_paths = [route.path for route in app.routes]
        assert "/products" in route_paths
        assert "/images" in route_paths
