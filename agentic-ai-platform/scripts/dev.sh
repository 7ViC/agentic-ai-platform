#!/usr/bin/env bash
# ============================================================
# dev.sh — Local development runner (no Docker needed)
#
# Usage:
#   ./scripts/dev.sh              Start dev server with auto-reload
#   ./scripts/dev.sh --seed       Seed the database first, then start
#   ./scripts/dev.sh --test       Run tests with coverage
#   ./scripts/dev.sh --setup      Create venv and install dependencies
# ============================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VENV_DIR=".venv"
PYTHON="${VENV_DIR}/bin/python"
PIP="${VENV_DIR}/bin/pip"

# ── Colors ─────────────────────────────────────────────────
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${BLUE}▸${NC} $1"; }
ok()    { echo -e "${GREEN}✓${NC} $1"; }
warn()  { echo -e "${YELLOW}!${NC} $1"; }

# ── Setup ──────────────────────────────────────────────────
setup_venv() {
    if [ ! -d "$VENV_DIR" ]; then
        info "Creating virtual environment..."
        python3 -m venv "$VENV_DIR"
        ok "Virtual environment created at $VENV_DIR"
    fi

    info "Installing dependencies..."
    $PIP install -q --upgrade pip
    $PIP install -q -r requirements.txt
    ok "Dependencies installed"
}

# ── Commands ───────────────────────────────────────────────
case "${1:-}" in
    --setup)
        setup_venv
        ok "Setup complete. Run ./scripts/dev.sh to start the server."
        ;;

    --seed)
        if [ ! -d "$VENV_DIR" ]; then setup_venv; fi

        # Copy .env from example if not present
        if [ ! -f .env ]; then
            cp .env.example .env
            warn "Created .env from .env.example — edit it to add your OPENAI_API_KEY"
        fi

        info "Seeding database..."
        $PYTHON scripts/seed_data.py
        ok "Database seeded"

        info "Starting dev server on http://localhost:8000 ..."
        $PYTHON -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
        ;;

    --test)
        if [ ! -d "$VENV_DIR" ]; then setup_venv; fi

        info "Running tests with coverage..."
        $PYTHON -m pytest tests/ -v --cov=app --cov-report=term-missing
        ;;

    --lint)
        if [ ! -d "$VENV_DIR" ]; then setup_venv; fi

        info "Running linter..."
        $PYTHON -m ruff check app/ tests/
        $PYTHON -m black --check app/ tests/
        ok "Lint passed"
        ;;

    --help|-h)
        echo ""
        echo "Usage: ./scripts/dev.sh [COMMAND]"
        echo ""
        echo "Commands:"
        echo "  (none)    Start the dev server with auto-reload"
        echo "  --setup   Create virtualenv and install dependencies"
        echo "  --seed    Seed database and start the dev server"
        echo "  --test    Run test suite with coverage"
        echo "  --lint    Run ruff + black checks"
        echo "  --help    Show this help"
        echo ""
        ;;

    *)
        if [ ! -d "$VENV_DIR" ]; then setup_venv; fi

        # Copy .env from example if not present
        if [ ! -f .env ]; then
            cp .env.example .env
            warn "Created .env from .env.example — edit it to add your OPENAI_API_KEY"
        fi

        echo ""
        echo "╔══════════════════════════════════════════════════════╗"
        echo "║  Agentic AI Platform — Local Development Server     ║"
        echo "╠══════════════════════════════════════════════════════╣"
        echo "║  Server:   http://localhost:8000                    ║"
        echo "║  API Docs: http://localhost:8000/docs               ║"
        echo "║  Health:   http://localhost:8000/health              ║"
        echo "╚══════════════════════════════════════════════════════╝"
        echo ""

        $PYTHON -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
        ;;
esac
