#!/usr/bin/env python3
"""
Seed the database with sample data for local development and demos.
Usage: python scripts/seed_data.py
"""

import asyncio
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import get_store


SAMPLE_TICKETS = [
    {"title": "Production database connection timeout errors", "description": "Users are reporting intermittent 504 errors when accessing the dashboard.", "priority": "critical", "category": "infrastructure", "requester_email": "sre-team@company.com"},
    {"title": "Employee onboarding automation failing for APAC region", "description": "The automated onboarding workflow for APAC employees is not triggering.", "priority": "high", "category": "workflow", "requester_email": "hr-ops@company.com"},
    {"title": "SSO login loop after IdP certificate rotation", "description": "Users stuck in a redirect loop when trying to SSO into internal tools.", "priority": "high", "category": "security", "requester_email": "security@company.com"},
    {"title": "Monthly cost report missing GCP billing data", "description": "The automated cost report for March shows $0 for all GCP services.", "priority": "medium", "category": "reporting", "requester_email": "finops@company.com"},
]

SAMPLE_KNOWLEDGE = [
    {"title": "Runbook: RDS Connection Pool Exhaustion", "content": "Symptoms: 504 timeout errors. Resolution: Check pg_stat_activity, kill long queries, increase max_connections.", "category": "infrastructure", "tags": json.dumps(["database", "rds", "runbook"])},
    {"title": "Guide: Employee Onboarding Workflow", "content": "The onboarding workflow automates IT provisioning. APAC requires manual IT step for SG, JP.", "category": "workflow", "tags": json.dumps(["onboarding", "hr", "guide"])},
    {"title": "KB: SAML Certificate Rotation", "content": "Pre-rotation: notify SP admins 48h in advance. Post-rotation redirect loop: update SP metadata.", "category": "security", "tags": json.dumps(["saml", "sso", "certificates"])},
]

SAMPLE_APPROVALS = [
    {"request_type": "software_purchase", "title": "Purchase Slack Enterprise Grid License", "description": "$45,000/year for 500 seats", "requester": "it-manager@company.com", "approver": "cto@company.com"},
    {"request_type": "access_grant", "title": "Production Database Read Access", "description": "Read-only access for analytics team (5 users)", "requester": "data-lead@company.com", "approver": "security@company.com"},
]


async def seed():
    print("🌱 Initializing data store...")
    store = get_store()
    await store.init()

    for table, items, label in [
        ("tickets", SAMPLE_TICKETS, "tickets"),
        ("knowledge_articles", [{**k, "is_active": True, "view_count": 0} for k in SAMPLE_KNOWLEDGE], "knowledge articles"),
        ("approval_requests", [{**a, "status": "pending", "auto_approved": False, "metadata": "{}"} for a in SAMPLE_APPROVALS], "approval requests"),
    ]:
        print(f"📝 Creating {len(items)} {label}...")
        for item in items:
            await store.insert(table, item)

    print("✨ Seed data loaded successfully!")


if __name__ == "__main__":
    asyncio.run(seed())
