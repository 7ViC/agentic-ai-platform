output "service_account_email" {
  value = google_service_account.app_sa.email
}

output "bigquery_dataset" {
  value = google_bigquery_dataset.main.dataset_id
}

output "redis_url" {
  value = "redis://${google_redis_instance.memory.host}:${google_redis_instance.memory.port}/0"
}

output "vpc_connector" {
  value = google_vpc_access_connector.conn.name
}

output "deploy_command" {
  value = <<-EOT
    gcloud run deploy ${var.app_name} \
      --source . \
      --region ${var.region} \
      --platform managed \
      --allow-unauthenticated \
      --port 8080 --cpu 2 --memory 1Gi \
      --service-account ${google_service_account.app_sa.email} \
      --vpc-connector ${google_vpc_access_connector.conn.name} \
      --set-secrets "GOOGLE_API_KEY=${google_secret_manager_secret.gemini_key.secret_id}:latest" \
      --set-env-vars "APP_ENV=production,GCP_PROJECT_ID=${var.project_id},BQ_DATASET=agentic_platform,REDIS_URL=redis://${google_redis_instance.memory.host}:${google_redis_instance.memory.port}/0"
  EOT
}
