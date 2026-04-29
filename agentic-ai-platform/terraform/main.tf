terraform {
  required_version = ">= 1.5"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 5.0" }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "apis" {
  for_each = toset([
    "run.googleapis.com", "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com", "secretmanager.googleapis.com",
    "bigquery.googleapis.com", "redis.googleapis.com", "compute.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

# BigQuery Dataset
resource "google_bigquery_dataset" "main" {
  dataset_id = "agentic_platform"
  location   = var.bq_location
  depends_on = [google_project_service.apis]
}

# Secret Manager — Gemini API Key
resource "google_secret_manager_secret" "gemini_key" {
  secret_id  = "${var.app_name}-gemini-key"
  replication { auto {} }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_version" "gemini_key_v" {
  secret      = google_secret_manager_secret.gemini_key.id
  secret_data = var.google_api_key
}

# Service Account
resource "google_service_account" "app_sa" {
  account_id   = "${var.app_name}-sa"
  display_name = "SA for ${var.app_name}"
}

resource "google_project_iam_member" "sa_bq" {
  project = var.project_id
  role    = "roles/bigquery.dataEditor"
  member  = "serviceAccount:${google_service_account.app_sa.email}"
}

resource "google_project_iam_member" "sa_bq_job" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.app_sa.email}"
}

resource "google_project_iam_member" "sa_secret" {
  project = var.project_id
  role    = "roles/secretmanager.secretAccessor"
  member  = "serviceAccount:${google_service_account.app_sa.email}"
}

resource "google_project_iam_member" "sa_log" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.app_sa.email}"
}

# Redis
resource "google_redis_instance" "memory" {
  name           = "${var.app_name}-redis"
  tier           = "BASIC"
  memory_size_gb = 1
  region         = var.region
  redis_version  = "REDIS_7_0"
  depends_on     = [google_project_service.apis]
}

resource "google_vpc_access_connector" "conn" {
  name          = "${var.app_name}-vpc"
  region        = var.region
  ip_cidr_range = "10.8.0.0/28"
  network       = "default"
  depends_on    = [google_project_service.apis]
}
