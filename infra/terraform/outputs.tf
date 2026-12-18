output "agent_service_account_email" {
  description = "Least-privilege service account email for Vertex AI Agent Engine or Cloud Run."
  value       = google_service_account.agent_runtime.email
}

output "secret_manager_secret_id" {
  description = "Secret Manager resource name for the Gemini API key."
  value       = google_secret_manager_secret.gemini_api_key.id
}

output "staging_bucket_url" {
  description = "GCS staging bucket URI for Vertex AI Agent Engine deployments."
  value       = "gs://${google_storage_bucket.agent_staging.name}"
}

output "artifact_registry_repo" {
  description = "Artifact Registry repository path for container builds."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.agent_containers.repository_id}"
}
