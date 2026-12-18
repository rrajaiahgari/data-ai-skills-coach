locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "dlp.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
  ])

  agent_sa_roles = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/dlp.user",
    "roles/logging.logWriter",
    "roles/secretmanager.secretAccessor",
  ])
}

resource "google_project_service" "enabled_apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_service_account" "agent_runtime" {
  account_id   = var.agent_service_account_id
  display_name = "Data & AI Skills Coach Runtime SA (${var.environment})"
  description  = "Least-privilege service account for the synthetic ADK Data & AI Skills Coach."
  depends_on   = [google_project_service.enabled_apis]
}

resource "google_project_iam_member" "agent_runtime_roles" {
  for_each = local.agent_sa_roles
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.agent_runtime.email}"
}

resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id  = var.gemini_api_key_secret_id
  depends_on = [google_project_service.enabled_apis]

  replication {
    auto {}
  }

  labels = {
    app         = "data-ai-skills-coach"
    environment = var.environment
  }
}

resource "google_storage_bucket" "agent_staging" {
  name                        = "${var.project_id}-data-ai-coach-staging-${var.environment}"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true
  depends_on                  = [google_project_service.enabled_apis]

  lifecycle_rule {
    action {
      type = "Delete"
    }
    condition {
      age = 30
    }
  }
}

resource "google_artifact_registry_repository" "agent_containers" {
  location      = var.region
  repository_id = "data-ai-skills-coach-${var.environment}"
  description   = "Container images for Data & AI Skills Coach deployments."
  format        = "DOCKER"
  depends_on    = [google_project_service.enabled_apis]
}
