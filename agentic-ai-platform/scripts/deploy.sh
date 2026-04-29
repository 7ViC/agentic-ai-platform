#!/usr/bin/env bash
# ============================================================
# deploy.sh — Deploy to GCP Cloud Run from source (no Docker)
#
# Uses Cloud Run's built-in Buildpacks to build the image
# directly from your source code in the cloud.
#
# Prerequisites:
#   - gcloud CLI installed and authenticated
#   - A GCP project with billing enabled
#
# Usage:
#   ./scripts/deploy.sh <PROJECT_ID> [REGION]
# ============================================================

set -euo pipefail

PROJECT_ID="${1:?Usage: deploy.sh <PROJECT_ID> [REGION]}"
REGION="${2:-us-central1}"
APP_NAME="agentic-ai-platform"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║  Deploying Agentic AI Platform to GCP Cloud Run     ║"
echo "║  Method: Source-based deploy (Cloud Buildpacks)      ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  Project:  ${PROJECT_ID}"
echo "║  Region:   ${REGION}"
echo "║  Service:  ${APP_NAME}"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── Step 1: Configure project ─────────────────────────────
echo "▸ [1/4] Configuring gcloud project..."
gcloud config set project "${PROJECT_ID}"

# ── Step 2: Enable required APIs ──────────────────────────
echo "▸ [2/4] Enabling required APIs..."
gcloud services enable \
    run.googleapis.com \
    cloudbuild.googleapis.com \
    artifactregistry.googleapis.com \
    secretmanager.googleapis.com \
    --quiet

# ── Step 3: Store secrets (if not already stored) ─────────
echo "▸ [3/4] Checking secrets..."
if ! gcloud secrets describe "${APP_NAME}-openai-key" --project="${PROJECT_ID}" &>/dev/null; then
    echo "   ⚠ Secret '${APP_NAME}-openai-key' not found."
    echo "   Create it with:"
    echo "     echo -n 'sk-your-key' | gcloud secrets create ${APP_NAME}-openai-key --data-file=-"
    echo ""
    echo "   Then re-run this script."
    exit 1
fi
echo "   ✓ OpenAI API key secret exists"

# ── Step 4: Deploy from source ────────────────────────────
echo "▸ [4/4] Deploying to Cloud Run from source..."
echo "   This will:"
echo "   • Upload your source code to Cloud Build"
echo "   • Build a container image using Buildpacks (no Dockerfile needed)"
echo "   • Push to Artifact Registry"
echo "   • Deploy to Cloud Run"
echo ""

gcloud run deploy "${APP_NAME}" \
    --source . \
    --region "${REGION}" \
    --platform managed \
    --allow-unauthenticated \
    --port 8080 \
    --cpu 2 \
    --memory 1Gi \
    --min-instances 0 \
    --max-instances 10 \
    --set-env-vars "APP_ENV=production,APP_PORT=8080" \
    --set-secrets "OPENAI_API_KEY=${APP_NAME}-openai-key:latest" \
    --timeout 300

# ── Done ──────────────────────────────────────────────────
SERVICE_URL=$(gcloud run services describe "${APP_NAME}" \
    --region="${REGION}" \
    --format="value(status.url)")

echo ""
echo "════════════════════════════════════════════════════════"
echo "✅ Deployment successful!"
echo ""
echo "   Service URL:  ${SERVICE_URL}"
echo "   Health:       ${SERVICE_URL}/health"
echo "   API Docs:     ${SERVICE_URL}/docs"
echo "   Redoc:        ${SERVICE_URL}/redoc"
echo ""
echo "   No Docker was used. Cloud Run built your app"
echo "   directly from source using Buildpacks."
echo "════════════════════════════════════════════════════════"
